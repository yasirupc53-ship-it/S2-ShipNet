#!/usr/bin/env python3
"""Class-specific multi-scale Grad-CAM comparison using the four frozen Fig.7 models.

Reuses the exact three images from the successful original Fig.7 run. The entire
backbone is evaluated normally with fixed weights. Pyramid feature tensors are
then treated as differentiable leaves at the RPN/ROI or detector-head boundary,
so we calculate true downstream derivatives without training or changing weights.
For all methods, the objective sums up to 20 actual ship confidence scores >=.25
after IoU .5 NMS for attribution-target selection only (top-1 if none qualify).
Per-level Grad-CAM = ReLU(sum_c(mean_hw(d score/d A_c)*A_c)). Resize/unpad,
min-max normalize each level and average, then normalize the combined map.
Use Faster R-CNN P2--P5, other models P3--P5. No hand-drawn blobs/GT hotspots.
"""
from __future__ import annotations
import gc, json, math, shutil, traceback
from pathlib import Path
import generate_s2shipnet_fig7_v1 as base
import run_s2shipnet_table2_v1 as t
ROOT=base.ROOT
SCRIPT=Path(__file__).resolve()
PRIOR=ROOT/'results/figure7_activation_v1/20261228T002606482325Z_19cbe788'
OUT=ROOT/'results/figure7_gradcam_v1'
CONF=.25
NMS_IOU=.5
MAX_TARGETS=20
ALPHA=.70
SIZE=base.SIZE


def require(ok,msg):t.require(ok,msg)


def frozen_selection():
    models,rr=base.audit()
    p=t.js(PRIOR/'protocol.json');c=t.js(PRIOR/'completion.json')
    require(c['status']=='PASSED' and c['activation_maps']==12 and c['protocol_sha256']==t.sha(PRIOR/'protocol.json'),'Prior Fig.7 incomplete')
    require(p['source_sha256']==t.sha(base.SCRIPT) and p['models']==models,'Original Fig.7 model/script provenance changed')
    require(p['test_manifest_sha256']==t.sha(base.TEST/'test_manifest.csv'),'Test manifest differs')
    by={Path(r['image']).name:r for r in rr}
    chosen=p['images']
    require([q['name'] for q in chosen]==['orig_151.png','orig_214.png','orig_501.png'],'Unexpected original Fig.7 scenes')
    require([q['scenario'] for q in chosen]==list(base.SCENARIOS),'Unexpected scenarios')
    for q in chosen:
        require(all(q[k]==v for k,v in by[q['name']].items()) and t.sha(base.TEST/q['image'])==q['image_sha256'],'Scene provenance changed')
    return models,chosen


def native_boxes_scores(output,model,name):
    import torch
    from torchvision.ops import box_convert
    if name=='faster_rcnn':
        require(isinstance(output,list) and len(output)==1,'Unexpected Faster R-CNN output')
        r=output[0];keep=r['labels']==1
        return r['boxes'][keep],r['scores'][keep]
    head=model.model[-1]
    require(int(head.nc)==1,'Expected one ship class')
    y=output[0] if isinstance(output,(tuple,list)) else output
    require(isinstance(y,torch.Tensor) and y.ndim==3 and y.shape[0]==1,'Unknown detector output shape: '+str(getattr(y,'shape',None)))
    if name=='rtdetr_l':
        require(y.shape[-1]==5,'Unexpected RT-DETR decoder shape '+str(y.shape))
        z=y[0];box=box_convert(z[:,:4],in_fmt='cxcywh',out_fmt='xyxy');scores=z[:,4]
    elif bool(getattr(head,'end2end',False)):
        # The postprocessed one-to-one score tensor may be detached internally.
        # If gradients are unavailable, stop with diagnostics rather than fabricate.
        require(y.shape[-1]==6,'Unexpected end-to-end YOLO output '+str(y.shape))
        z=y[0];keep=z[:,5]==0;box=z[keep,:4];scores=z[keep,4]
    else:
        if y.shape[1]==5:z=y[0].transpose(0,1)
        else:
            require(y.shape[-1]==5,'Unexpected YOLO output shape '+str(y.shape));z=y[0]
        box=z[:,:4] if bool(getattr(head,'xyxy',False)) else box_convert(z[:,:4],in_fmt='cxcywh',out_fmt='xyxy')
        scores=z[:,4]
    return box,scores


def target_score(boxes,scores):
    """Indices chosen with detached scores/boxes; gradient from real live scores."""
    import torch
    from torchvision.ops import nms
    require(scores.ndim==1 and boxes.shape==(len(scores),4),'Invalid target scores')
    require(torch.isfinite(scores).all().item() and torch.isfinite(boxes).all().item(),'Nonfinite detections')
    require((scores>=0).all().item() and (scores<=1).all().item(),'Expected post-sigmoid/softmax confidence')
    valid=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    inds=torch.where(valid)[0]
    require(len(inds)>0,'No valid candidate boxes for gradient attribution')
    # Keep at most 1000 candidates for deterministic memory/runtime.
    inds=inds[scores.detach()[inds].argsort(descending=True)[:1000]]
    eligible=inds[scores.detach()[inds]>=CONF]
    fallback=len(eligible)==0
    if fallback:keep=inds[:1]
    else:
        keep=eligible[nms(boxes.detach()[eligible].float(),scores.detach()[eligible].float(),NMS_IOU)[:MAX_TARGETS]]
    score=scores[keep].sum()
    require(score.requires_grad,'Prediction score disconnected from gradients (possibly a detached deployment head)')
    return score,dict(candidates=int(len(inds)),targets=int(len(keep)),fallback_top1=bool(fallback),
        confidence_scores=scores.detach()[keep].cpu().tolist(),target_boxes_xyxy=boxes.detach()[keep].cpu().tolist(),objective=float(score.detach().cpu()))


def gradcam(model,name,x):
    import torch
    collected={};all_shapes=[]
    valid_strides=(4,8,16,32) if name=='faster_rcnn' else (8,16,32)
    # Frozen backbone features, actual downstream derivative w.r.t. each feature.
    model.requires_grad_(False)
    def transform(k,a):
        require(isinstance(a,torch.Tensor) and a.ndim==4 and a.shape[0]==1,'Unexpected feature tensor')
        h,w=a.shape[-2:];require(h==w and SIZE%h==0,'Unexpected feature grid')
        stride=SIZE//h;all_shapes.append([str(k),list(a.shape),stride])
        if stride not in valid_strides:return a
        require(stride not in collected,'Multiple features at the same stride')
        # The stored leaf is in the real prediction path, including actual weights.
        leaf=a.detach().requires_grad_(True)
        collected[stride]=(str(k),leaf)
        return leaf
    if name=='faster_rcnn':
        def hook(_,args,out):
            require(hasattr(out,'items'),'Unexpected FPN output')
            return type(out)((k,transform(k,v)) for k,v in out.items())
        h=model.backbone.register_forward_hook(hook);layer='backbone FPN output'
    else:
        def hook(_,args):
            require(args and isinstance(args[0],(list,tuple)),'Unexpected detector-head feature inputs')
            xs=args[0];ys=type(xs)(transform(i,v) for i,v in enumerate(xs))
            return (ys,*args[1:])
        h=model.model[-1].register_forward_pre_hook(hook);layer=type(model.model[-1]).__name__+' pre-head input'
    try:
        with torch.enable_grad():
            output=model([x[0]]) if name=='faster_rcnn' else model(x)
            require(set(collected)==set(valid_strides),'Missing pyramid scale: '+str(all_shapes))
            boxes,scores=native_boxes_scores(output,model,name)
            scalar,meta=target_score(boxes,scores)
            feats=[collected[s][1] for s in valid_strides]
            grads=torch.autograd.grad(scalar,feats,allow_unused=True,retain_graph=False,create_graph=False)
        raw={};details=[];connected=0
        for s,a,g in zip(valid_strides,feats,grads):
            if g is None:
                cam=torch.zeros_like(a[0,0]);gnorm=0.;used=False
            else:
                require(torch.isfinite(g).all().item(),'Nonfinite gradient at stride '+str(s))
                connected+=1;used=True;gnorm=float(g.detach().float().abs().mean().cpu())
                weights=g.detach().float().mean((2,3),keepdim=True)
                cam=(weights*a.detach().float()).sum(1)[0].relu()
            require(torch.isfinite(cam).all().item(),'Nonfinite Grad-CAM')
            raw[s]=cam.cpu().numpy();details.append(dict(stride=s,feature_index=collected[s][0],gradient_connected=used,mean_abs_gradient=gnorm,raw_min=float(cam.min().cpu()),raw_max=float(cam.max().cpu())))
        require(connected>0,'All gradients disconnected; do not fabricate heatmaps')
        return raw,dict(layer=layer,all_feature_shapes=all_shapes,scales=details,**meta)
    finally:h.remove()


def overlay(raw,rgb,geometry):
    import cv2,numpy as np,matplotlib
    g=geometry;parts=[];range_info=[]
    for s,a in sorted(raw.items()):
        require(a.shape==(SIZE//s,SIZE//s) and np.isfinite(a).all(),'Wrong Grad-CAM shape')
        full=cv2.resize(a.astype(np.float32),(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
        crop=full[g['top']:g['top']+g['resize_height'],g['left']:g['left']+g['resize_width']]
        native=cv2.resize(crop,(g['width'],g['height']),interpolation=cv2.INTER_LINEAR)
        lo,hi=float(native.min()),float(native.max())
        part=np.clip((native-lo)/(hi-lo),0,1) if hi>lo else np.zeros_like(native)
        parts.append(part);range_info.append(dict(stride=s,raw_min_native=lo,raw_max_native=hi,nonconstant=hi>lo))
    combined=np.stack(parts).mean(0).astype(np.float32)
    lo,hi=float(combined.min()),float(combined.max())
    norm=np.clip((combined-lo)/(hi-lo),0,1) if hi>lo else np.zeros_like(combined)
    heat=matplotlib.colormaps['jet'](norm)[...,:3]
    blend=np.rint((1-ALPHA)*rgb.astype(np.float32)+ALPHA*heat*255).clip(0,255).astype(np.uint8)
    return norm,blend,dict(level_ranges=range_info,combined_min_before_normalization=lo,combined_max_before_normalization=hi,degenerate=hi<=lo)


def compose(run,chosen,overlays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(4,3,figsize=(8.1,10.0),squeeze=False)
    fig.subplots_adjust(left=.13,right=.99,top=.955,bottom=.08,wspace=.025,hspace=.035)
    for j,q in enumerate(chosen):axs[0,j].set_title(q['scenario'],fontsize=11,pad=5)
    for i,name in enumerate(base.ORDER):
        for j,q in enumerate(chosen):
            a=axs[i,j];a.imshow(overlays[name,q['name']],interpolation='nearest');a.set_xticks([]);a.set_yticks([])
            for spine in a.spines.values():spine.set_visible(False)
            if j==0:a.set_ylabel(base.NAMES[name],fontsize=11,rotation=90,labelpad=8)
    cax=fig.add_axes([.36,.035,.38,.014]);cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='jet'),cax=cax,orientation='horizontal',ticks=[0,.5,1])
    cb.set_label('Normalized Grad-CAM',fontsize=9);cb.ax.tick_params(labelsize=8)
    fig.savefig(run/'Fig7_GradCAM.png',dpi=600,bbox_inches='tight',pad_inches=.055)
    fig.savefig(run/'Fig7_GradCAM.pdf',bbox_inches='tight',pad_inches=.055)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np,torch
    from PIL import Image
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    print('FIGURE 7 GRAD-CAM RUN:',run,flush=True)
    try:
        models,chosen=frozen_selection();t.save(run/'protocol.json',dict(status='FROZEN',source_sha256=t.sha(SCRIPT),
          previous_figure_protocol_sha256=t.sha(PRIOR/'protocol.json'),source_test_protocol_sha256=t.sha(base.TEST/'protocol.json'),
          runtime=t.verify_runtime(),models=models,images=chosen,image_size=SIZE,confidence=CONF,nms_iou=NMS_IOU,max_targets=MAX_TARGETS,
          target='sum of selected native single-class detection probabilities; top-1 fallback when none >= threshold; selection-only NMS',
          attribution='standard Grad-CAM on each native pyramid feature P2-P5 for Faster R-CNN and P3-P5 otherwise; true downstream gradient; frozen feature values',
          aggregation='bilinear resize and unpad each heatmap; independent min-max per level, equal mean, final min-max per panel; zeros retained; no Gaussian blobs or GT use',
          overlay_alpha=ALPHA,colormap='jet',training_performed=False,accuracy_evaluation_performed=False,
          limitation='Relative qualitative confidence attribution, conditional on selected detections; different pyramid architectures; not an absolute cross-model intensity measure'))
        shutil.copy2(SCRIPT,run/'source_snapshot.py');t.csvout(run/'selected_images.csv',chosen)
        print('SAME SCENES:',[(q['name'],q['scenario']) for q in chosen],flush=True)
        maps={};reports=[];failures=[]
        for m in models:
            name=m['id'];model=None
            try:
                print('GRAD-CAM:',base.NAMES[name],flush=True);model=base.read_model(m)
                for q in chosen:
                    d=run/'maps'/name/Path(q['name']).stem;d.mkdir(parents=True,exist_ok=False)
                    try:
                        rgb,x,g=base.read_input(base.TEST/q['image'])
                        raw,meta=gradcam(model,name,x)
                        norm,blend,note=overlay(raw,rgb,g)
                        for s,v in raw.items():np.save(d/f'gradcam_stride{s}.npy',v,allow_pickle=False)
                        np.save(d/'normalized_native.npy',norm,allow_pickle=False);Image.fromarray(blend).save(d/'overlay.png')
                        record=dict(model=name,image=q['name'],checkpoint_sha256=m['sha256'],image_sha256=q['image_sha256'],geometry=g,**meta,**note,
                            file_hashes={p.name:t.sha(p) for p in sorted(d.iterdir()) if p.is_file()})
                        t.save(d/'metadata.json',record);maps[name,q['name']]=blend;reports.append(record)
                        print('PASS',name,q['name'],'targets',meta['targets'],'degenerate',note['degenerate'],flush=True)
                        del x,raw,norm
                    except Exception as e:
                        t.save(d/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));failures.append([name,q['name'],repr(e)])
                        print('FAILED (preserved)',name,q['name'],repr(e),flush=True)
                    finally:gc.collect();torch.cuda.empty_cache()
            except Exception as e:
                failures.append([name,'model',repr(e)]);print('MODEL FAILED',name,repr(e),flush=True)
            finally:
                del model;gc.collect();torch.cuda.empty_cache()
        if failures:t.save(run/'failure_summary.json',failures)
        require(len(maps)==12 and not failures,'Incomplete Grad-CAM comparison; inspect failure_summary.json')
        compose(run,chosen,maps)
        t.save(run/'completion.json',dict(status='PASSED',models=4,scenes=3,maps=12,protocol_sha256=t.sha(run/'protocol.json'),
            panels=reports,degenerate_panels=[dict(model=r['model'],image=r['image']) for r in reports if r['degenerate']],
            png_sha256=t.sha(run/'Fig7_GradCAM.png'),pdf_sha256=t.sha(run/'Fig7_GradCAM.pdf'),training_performed=False))
        print('FIGURE 7 GRAD-CAM COMPLETE:',run/'Fig7_GradCAM.png',flush=True)
        print('PDF:',run/'Fig7_GradCAM.pdf',flush=True)
    except BaseException as e:
        t.save(run/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
