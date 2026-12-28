#!/usr/bin/env python3
"""Fig. 7: genuine spatial activation maps from the frozen SSTD detectors.

Same 1024-square letterboxed RGB input for all four models. P3/stride-8
feature magnitude: mean(abs(activation), channels), then bilinear resize,
remove padding and per-panel min-max normalize. Not Grad-CAM, predicted
boxes, saliency labels, or a Gaussian reconstruction. No model training.
Default scene selection: nearest median positive ship count within each
previously reviewed scenario, alphabetical filename tie-break. Alternatively
provide three exact test filenames in the desired display order with --images.
"""
from __future__ import annotations
import argparse, gc, json, math, shutil, traceback
from pathlib import Path
from collections import Counter
import run_s2shipnet_table2_v1 as t
import evaluate_s2shipnet_table2_v1 as ev

ROOT=t.ROOT
SCRIPT=Path(__file__).resolve()
TEST=ROOT/'results/independent_test_table2_v1/20261227T094629416543Z_2573dfeb'
OUT=ROOT/'results/figure7_activation_v1'
SCENES=ROOT/'SSTD_scene_labels_complete.csv'
ORDER=('faster_rcnn','yolov11n','rtdetr_l','s2shipnet')
NAMES={'faster_rcnn':'Faster R-CNN','yolov11n':'YOLOv11n','rtdetr_l':'RT-DETR-L','s2shipnet':'S²-ShipNet'}
EPOCHS=dict(zip(ORDER,(6,21,27,32)))
SCENARIOS=('Offshore','Harbor','Dense Clutter')
SIZE=1024
STRIDE=8
ALPHA=.65
REQUIRE=t.require


def audit():
    """Uses the already completed Table 2 run, never reselects by test scores."""
    protocol,rr=ev.check(TEST)
    complete=t.js(TEST/'completion.json')
    REQUIRE(complete['status']=='PASSED' and complete['models']==10 and complete['images']==147 and complete['instances']==1175 and complete['protocol_sha256']==t.sha(TEST/'protocol.json'),'Table 2 test not complete')
    manifests={m['id']:m for m in t.js(TEST/'checkpoint_manifest.json')}
    models=[]
    for name in ORDER:
        m=manifests[name]
        REQUIRE(m['selected_epoch']==EPOCHS[name] and t.sha(ROOT/m['checkpoint'])==m['sha256'],'Frozen checkpoint changed: '+name)
        reports=list((TEST/'models'/name).glob('*/result.json'))
        REQUIRE(len(reports)==1,'Unique prior test result required: '+name)
        r=t.js(reports[0])
        REQUIRE(r['status']=='PASSED' and r['test_evaluated'] is True and r['training_performed'] is False and r['checkpoint_sha256']==m['sha256'] and r['selected_epoch']==EPOCHS[name] and r['protocol_sha256']==t.sha(TEST/'protocol.json') and r['images']==147,'Prior test provenance changed')
        models.append({**m,'prior_test_report':str(reports[0].relative_to(ROOT)),'prior_test_report_sha256':t.sha(reports[0])})
    return models,rr


def choose(rr,labels,images=None):
    import statistics
    by={Path(r['image']).name:r for r in rr}
    REQUIRE(len(by)==147,'Duplicate test names')
    labrows=t.rows(labels)
    REQUIRE(len(labrows)==147 and len({x['image'] for x in labrows})==147,'Need the completed 147-scene CSV')
    scene={}
    for r in labrows:
        REQUIRE(r['image'] in by and r['image_sha256']==by[r['image']]['image_sha256'] and r['scenario'] in SCENARIOS,'Invalid scene row: '+r['image'])
        scene[r['image']]=r['scenario']
    REQUIRE(Counter(scene.values())=={'Offshore':92,'Harbor':23,'Dense Clutter':32},'Unexpected scene classification counts')
    if images:
        REQUIRE(len(set(images))==len(images)==3 and all(x in by for x in images),'Specify three unique exact SSTD test filenames')
        names=images
    else:
        names=[]
        for cat in SCENARIOS:
            candidates=[n for n,r in by.items() if scene[n]==cat and int(r['instances'])>0]
            REQUIRE(candidates,'No positive scene: '+cat)
            med=statistics.median(int(by[n]['instances']) for n in candidates)
            names.append(min(candidates,key=lambda n:(abs(int(by[n]['instances'])-med),n)))
    return [dict(by[n],name=n,scenario=scene[n]) for n in names]


def read_input(path):
    import cv2, numpy as np, torch
    bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
    REQUIRE(bgr is not None,'Cannot decode '+str(path))
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    h,w=rgb.shape[:2];ratio=min(SIZE/h,SIZE/w)
    nw,nh=max(1,round(w*ratio)),max(1,round(h*ratio))
    x0,y0=(SIZE-nw)//2,(SIZE-nh)//2
    canvas=np.full((SIZE,SIZE,3),114,dtype=np.uint8)
    canvas[y0:y0+nh,x0:x0+nw]=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LINEAR)
    xt=torch.from_numpy(np.ascontiguousarray(canvas.transpose(2,0,1)))[None].to('cuda',dtype=torch.float32)/255.
    return rgb,xt,{'height':h,'width':w,'resize_height':nh,'resize_width':nw,'top':y0,'left':x0,'input_size':SIZE}


def read_model(m):
    import torch
    from ultralytics import YOLO,RTDETR
    name=m['id'];ck=ROOT/m['checkpoint']
    REQUIRE(t.sha(ck)==m['sha256'],'Checkpoint changed')
    if name=='faster_rcnn':
        state=torch.load(ck,map_location='cpu',weights_only=False)
        REQUIRE(state['epoch']==EPOCHS[name] and state['model_name']==name,'Wrong Faster R-CNN checkpoint')
        model,_=t.build_custom(name,False,state['config'])
        model.load_state_dict(state['state'],strict=True)
        del state
        return model.cuda().float().eval()
    wrapper=(RTDETR if name=='rtdetr_l' else YOLO)(str(ck))
    core=wrapper.model.cuda().float().eval()
    if name=='s2shipnet':
        from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
        REQUIRE(isinstance(core,E2DetectionModel) and getattr(core,'same_encoder',None) is not None,'Expected complete proposed architecture')
    return core


def feature_map(model,name,x):
    import torch
    target=(SIZE//STRIDE,SIZE//STRIDE)
    captured=[]
    shapes=[]
    with torch.inference_mode():
        if name=='faster_rcnn':
            # torchvision's own normalization, no extra external normalization.
            images,_=model.transform([x[0]],None)
            REQUIRE(tuple(images.tensors.shape[-2:])==(SIZE,SIZE),'Faster R-CNN input resized unexpectedly')
            feats=model.backbone(images.tensors)
            REQUIRE(hasattr(feats,'items'),'Expected FPN feature dictionary')
            seq=list(feats.items());layer='backbone FPN output'
            for k,v in seq:
                shapes.append([str(k),list(v.shape)])
                if v.ndim==4 and tuple(v.shape[-2:])==target:captured.append((str(k),v.float().abs().mean(1)[0].cpu().numpy()))
        else:
            head=model.model[-1];layer=str(type(head).__name__)+' pre-head input'
            def hook(_,args):
                REQUIRE(args and isinstance(args[0],(list,tuple)),'Unexpected detection head feature list')
                for i,v in enumerate(args[0]):
                    REQUIRE(isinstance(v,torch.Tensor) and v.ndim==4,'Unexpected non-spatial head input')
                    shapes.append([str(i),list(v.shape)])
                    if tuple(v.shape[-2:])==target:captured.append((str(i),v.float().abs().mean(1)[0].cpu().numpy()))
            handle=head.register_forward_pre_hook(hook)
            try:
                model(x)
            finally:handle.remove()
    REQUIRE(len(captured)==1,'Expected exactly one stride-8 feature, observed '+str(shapes))
    ix,raw=captured[0]
    return raw,dict(layer=layer,feature_index=ix,all_feature_shapes=shapes,stride=STRIDE,reduction='channel mean of absolute activation')


def make_overlay(raw,rgb,geometry):
    import cv2,numpy as np
    import matplotlib
    REQUIRE(raw.shape==(SIZE//STRIDE,SIZE//STRIDE) and np.isfinite(raw).all(),'Invalid activation tensor')
    up=cv2.resize(raw.astype(np.float32),(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
    g=geometry
    crop=up[g['top']:g['top']+g['resize_height'],g['left']:g['left']+g['resize_width']]
    native=cv2.resize(crop,(g['width'],g['height']),interpolation=cv2.INTER_LINEAR)
    lo,hi=float(native.min()),float(native.max())
    REQUIRE(math.isfinite(lo) and math.isfinite(hi) and hi>lo,'Degenerate activation; cannot normalize')
    norm=np.clip((native-lo)/(hi-lo),0,1).astype(np.float32)
    heat=matplotlib.colormaps['jet'](norm)[...,:3]
    blend=np.rint((1-ALPHA)*rgb.astype(np.float32)+ALPHA*heat*255).clip(0,255).astype(np.uint8)
    return norm,blend,{'min_raw_unpadded':lo,'max_raw_unpadded':hi,'normalization':'independent min-max for each image/model; no absolute cross-model amplitude comparison'}


def compose(run,chosen,overlays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(4,3,figsize=(8.1,10.0),squeeze=False)
    fig.subplots_adjust(left=.13,right=.99,top=.955,bottom=.08,wspace=.025,hspace=.035)
    for j,q in enumerate(chosen):
        axs[0,j].set_title(q['scenario'],fontsize=11,pad=5)
    for i,name in enumerate(ORDER):
        for j,q in enumerate(chosen):
            a=axs[i,j];a.imshow(overlays[name,q['name']],interpolation='nearest');a.set_xticks([]);a.set_yticks([])
            for spine in a.spines.values():spine.set_visible(False)
            if j==0:a.set_ylabel(NAMES[name],fontsize=11,rotation=90,labelpad=8)
    cax=fig.add_axes([.36,.035,.38,.014]);cbar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='jet'),cax=cax,orientation='horizontal',ticks=[0,.5,1])
    cbar.set_label('Normalized activation magnitude',fontsize=9);cbar.ax.tick_params(labelsize=8)
    fig.savefig(run/'Fig7_activation_heatmap.png',dpi=600,bbox_inches='tight',pad_inches=.055)
    fig.savefig(run/'Fig7_activation_heatmap.pdf',bbox_inches='tight',pad_inches=.055)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np, torch
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels',type=Path,default=SCENES)
    p.add_argument('--images',nargs=3,metavar='TEST_IMAGE',help='Optional three exact filenames from the fixed held-out test set')
    a=p.parse_args();labels=a.labels.resolve()
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    print('FIGURE 7 RUN:',run,flush=True)
    try:
        models,rr=audit();chosen=choose(rr,labels,a.images)
        t.save(run/'protocol.json',{'status':'FROZEN','source_sha256':t.sha(SCRIPT),'table2_protocol_sha256':t.sha(TEST/'protocol.json'),
          'test_manifest_sha256':t.sha(TEST/'test_manifest.csv'),'scene_labels_sha256':t.sha(labels),'runtime':t.verify_runtime(),
          'models':models,'images':chosen,'selection':'explicit user filenames' if a.images else 'median positive GT count in each scenario; filename tie-break; no predictions used',
          'input':'identical RGB square 1024 letterbox, padding 114, bilinear interpolation, original intensity; native Faster R-CNN normalization',
          'heatmap':'stride-8 detection features (Faster R-CNN FPN P3, others detection-head input), mean absolute activation over channels, bilinear resize, unpad, resize to original, min-max per panel, jet, no smoothing or target annotations',
          'alpha':ALPHA,'training_performed':False,'limitation':'Qualitative, class-agnostic feature magnitude; not Grad-CAM or evidence of detection rates; color represents within-panel relative activity.'})
        shutil.copy2(SCRIPT,run/'source_snapshot.py')
        t.csvout(run/'selected_images.csv',chosen)
        print('SELECTED IMAGES:',[(x['name'],x['scenario'],x['instances']) for x in chosen],flush=True)
        maps={};report=[]
        for m in models:
            name=m['id'];print('ACTIVATION:',NAMES[name],flush=True)
            model=read_model(m)
            try:
                for q in chosen:
                    rgb,x,g=read_input(TEST/q['image'])
                    raw,meta=feature_map(model,name,x)
                    norm,blend,stats=make_overlay(raw,rgb,g)
                    d=run/'maps'/name/Path(q['name']).stem;d.mkdir(parents=True,exist_ok=False)
                    np.save(d/'activation_stride8.npy',raw,allow_pickle=False)
                    np.save(d/'normalized_native.npy',norm,allow_pickle=False)
                    Image.fromarray(blend).save(d/'overlay.png')
                    maps[name,q['name']]=blend
                    detail=dict(model=name,image=q['name'],image_sha256=q['image_sha256'],checkpoint_sha256=m['sha256'],geometry=g,**meta,**stats,
                       raw_map=str((d/'activation_stride8.npy').relative_to(run)),raw_map_sha256=t.sha(d/'activation_stride8.npy'),
                       normalized_map_sha256=t.sha(d/'normalized_native.npy'),overlay_sha256=t.sha(d/'overlay.png'))
                    t.save(d/'metadata.json',detail);report.append(detail)
                    print('PASS',name,q['name'],meta['layer'],meta['feature_index'],raw.shape,flush=True)
                    del x,raw,norm
            finally:
                del model;gc.collect();torch.cuda.empty_cache()
        REQUIRE(len(maps)==12,'Incomplete activation figure')
        compose(run,chosen,maps)
        t.save(run/'completion.json',{'status':'PASSED','models':4,'scenes':3,'activation_maps':12,'protocol_sha256':t.sha(run/'protocol.json'),
            'panel_details':report,'figure_png_sha256':t.sha(run/'Fig7_activation_heatmap.png'),'figure_pdf_sha256':t.sha(run/'Fig7_activation_heatmap.pdf'),
            'training_performed':False,'accuracy_evaluation_performed':False})
        print('FIGURE 7 COMPLETE:',run/'Fig7_activation_heatmap.png',flush=True)
        print('PDF:',run/'Fig7_activation_heatmap.pdf',flush=True)
    except BaseException as e:
        t.save(run/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
