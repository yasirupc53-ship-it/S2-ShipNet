#!/usr/bin/env python3
"""Recover Fig.7 Grad-CAM using verified RT-DETR-L output format.
Default: reuse nine successful panels byte-for-byte, compute only missing
RT-DETR-L panels. Original run and frozen weights are untouched.
Optional `all`: regenerate all twelve panels with corrected parser.
"""
from __future__ import annotations
import argparse, gc, shutil, traceback
from pathlib import Path
import generate_s2shipnet_fig7_gradcam_v1 as old
import generate_s2shipnet_fig7_v1 as base
import run_s2shipnet_table2_v1 as t

ROOT=old.ROOT
SCRIPT=Path(__file__).resolve()
OLD_SCRIPT=old.SCRIPT
FAILED=ROOT/'results/figure7_gradcam_v1/20261228T022157748852Z_e2289ef1'
OUT=ROOT/'results/figure7_gradcam_v2'
ORIGINAL_PARSER=old.native_boxes_scores

def require(ok,msg):t.require(ok,msg)

def corrected_parser(output,model,name):
    if name!='rtdetr_l':return ORIGINAL_PARSER(output,model,name)
    import torch
    from torchvision.ops import box_convert
    head=model.model[-1]
    require(int(head.nc)==1,'Expected one RT-DETR ship class')
    y=output[0] if isinstance(output,(tuple,list)) else output
    require(isinstance(y,torch.Tensor) and y.ndim==3 and y.shape[0]==1,'Unexpected RT-DETR shape')
    # Installed Ultralytics 8.4.257 RTDETRDecoder.postprocess returns:
    # [cx, cy, w, h, sigmoid(class_score), class_index].
    # Do not treat these first four values as corner coordinates.
    require(y.shape[-1]==6,'Expected installed six-column RT-DETR postprocess output')
    z=y[0]
    require(torch.isfinite(z).all().item() and (z[:,5]==0).all().item(),'Unexpected RT-DETR class/score values')
    boxes=box_convert(z[:,:4],in_fmt='cxcywh',out_fmt='xyxy')
    return boxes,z[:,4]  # Preserve the actual differentiable score tensor.


def check_previous(models,chosen):
    p=t.js(FAILED/'protocol.json')
    require(p['status']=='FROZEN' and p['source_sha256']==t.sha(OLD_SCRIPT),'v1 script differs from saved run')
    require(p['models']==models and p['images']==chosen,'Model or scene manifest changed')
    require(p['previous_figure_protocol_sha256']==t.sha(old.PRIOR/'protocol.json') and p['source_test_protocol_sha256']==t.sha(base.TEST/'protocol.json'),'Source protocol changed')
    require(p['runtime']==t.verify_runtime() and p['confidence']==old.CONF and p['nms_iou']==old.NMS_IOU and p['max_targets']==old.MAX_TARGETS and p['overlay_alpha']==old.ALPHA,'Previous settings changed')
    require(p['training_performed'] is False and p['accuracy_evaluation_performed'] is False,'Unexpected previous protocol')
    failures=t.js(FAILED/'failure_summary.json')
    require(len(failures)==3 and {tuple(x[:2]) for x in failures}=={('rtdetr_l',q['name']) for q in chosen} and all('Unexpected RT-DETR decoder shape' in x[2] for x in failures),'Not the expected three RT-DETR output failures')
    return p


def reuse_panel(run,m,q):
    import numpy as np
    from PIL import Image
    name=m['id'];relative=Path('maps')/name/Path(q['name']).stem
    src=FAILED/relative;dest=run/relative
    require((src/'metadata.json').is_file() and not (src/'failure.json').exists(),'Missing original successful panel')
    r=t.js(src/'metadata.json')
    require(r['model']==name and r['image']==q['name'] and r['checkpoint_sha256']==m['sha256'] and r['image_sha256']==q['image_sha256'],'Panel provenance differs')
    files=r['file_hashes']
    require(set(files)=={p.name for p in src.iterdir() if p.is_file() and p.name!='metadata.json'} and 'overlay.png' in files and 'normalized_native.npy' in files,'Unexpected panel files')
    for fname,digest in files.items():require(t.sha(src/fname)==digest,'Previous panel file changed: '+fname)
    require(r['degenerate'] is False,'Previously successful panel is degenerate')
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(src,dest)
    for fname,digest in files.items():require(t.sha(dest/fname)==digest,'Copy hash mismatch: '+fname)
    require(t.sha(dest/'metadata.json')==t.sha(src/'metadata.json'),'Metadata copy mismatch')
    with Image.open(dest/'overlay.png') as im:blend=np.asarray(im.convert('RGB')).copy()
    require(blend.shape[:2]==(r['geometry']['height'],r['geometry']['width']),'Wrong overlay dimensions')
    print('REUSED VERIFIED',name,q['name'],flush=True)
    return blend,{**r,'recovered_from':str((src/'metadata.json').relative_to(ROOT)),'recovered_metadata_sha256':t.sha(src/'metadata.json')}


def recover():
    import matplotlib
    matplotlib.use('Agg')
    import numpy as np,torch
    from PIL import Image
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    print('FIGURE 7 GRAD-CAM RECOVERY:',run,flush=True)
    try:
        models,chosen=old.frozen_selection();p=check_previous(models,chosen)
        t.save(run/'protocol.json',dict(p,source_sha256=t.sha(SCRIPT),original_gradcam_source_sha256=t.sha(OLD_SCRIPT),
             previous_failed_run=str(FAILED.relative_to(ROOT)),previous_failed_protocol_sha256=t.sha(FAILED/'protocol.json'),
             correction='RT-DETR postprocess outputs [cx,cy,w,h,score,class_index]; convert center-size boxes to xyxy; preserve native differentiable confidence; class index 0',
             recovery='Reuse the nine completed panels byte-for-byte; only recompute the three RT-DETR-L panels. All visualization parameters unchanged.'))
        shutil.copy2(SCRIPT,run/'source_snapshot.py');shutil.copy2(OLD_SCRIPT,run/'original_gradcam_source_snapshot.py')
        t.csvout(run/'selected_images.csv',chosen)
        maps={};reports=[]
        for m in models:
            if m['id']=='rtdetr_l':continue
            for q in chosen:
                blend,r=reuse_panel(run,m,q);maps[m['id'],q['name']]=blend;reports.append(r)
        require(len(maps)==9,'Expected nine verified existing panels')
        m=next(m for m in models if m['id']=='rtdetr_l');model=base.read_model(m)
        old.native_boxes_scores=corrected_parser
        try:
            for q in chosen:
                print('RECOMPUTING RT-DETR-L',q['name'],flush=True)
                d=run/'maps/rtdetr_l'/Path(q['name']).stem;d.mkdir(parents=True,exist_ok=False)
                try:
                    rgb,x,g=base.read_input(base.TEST/q['image'])
                    raw,meta=old.gradcam(model,'rtdetr_l',x)
                    norm,blend,note=old.overlay(raw,rgb,g)
                    for s,v in raw.items():np.save(d/f'gradcam_stride{s}.npy',v,allow_pickle=False)
                    np.save(d/'normalized_native.npy',norm,allow_pickle=False);Image.fromarray(blend).save(d/'overlay.png')
                    r=dict(model='rtdetr_l',image=q['name'],checkpoint_sha256=m['sha256'],image_sha256=q['image_sha256'],geometry=g,**meta,**note,
                           file_hashes={f.name:t.sha(f) for f in sorted(d.iterdir()) if f.is_file()})
                    t.save(d/'metadata.json',r);maps['rtdetr_l',q['name']]=blend;reports.append(r)
                    print('PASS rtdetr_l',q['name'],'targets',meta['targets'],'degenerate',note['degenerate'],flush=True)
                    del x,raw,norm
                except Exception as e:
                    t.save(d/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
                finally:gc.collect();torch.cuda.empty_cache()
        finally:
            del model;gc.collect();torch.cuda.empty_cache();old.native_boxes_scores=ORIGINAL_PARSER
        require(len(maps)==12,'Incomplete Grad-CAM comparison')
        old.compose(run,chosen,maps)
        t.save(run/'completion.json',dict(status='PASSED',models=4,scenes=3,maps=12,reused_panels=9,new_panels=3,
             protocol_sha256=t.sha(run/'protocol.json'),panels=reports,degenerate_panels=[dict(model=r['model'],image=r['image']) for r in reports if r['degenerate']],
             png_sha256=t.sha(run/'Fig7_GradCAM.png'),pdf_sha256=t.sha(run/'Fig7_GradCAM.pdf'),training_performed=False,accuracy_evaluation_performed=False))
        print('FIGURE 7 GRAD-CAM COMPLETE:',run/'Fig7_GradCAM.png',flush=True)
        print('PDF:',run/'Fig7_GradCAM.pdf',flush=True)
    except BaseException as e:
        t.save(run/'failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('recover','all'),default='recover',nargs='?');a=p.parse_args()
    if a.mode=='recover':recover()
    else:
        # Complete re-run only when explicitly requested, separate versioned folder.
        old.native_boxes_scores=corrected_parser;old.OUT=OUT;old.SCRIPT=SCRIPT
        old.main()

if __name__=='__main__':main()
