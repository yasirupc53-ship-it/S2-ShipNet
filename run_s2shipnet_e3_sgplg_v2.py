#!/usr/bin/env python3
"""E3 SGPLG pilot v2: native-size teacher-confirmed saliency, train-only photometric views.

Generation and evaluation are separate. This does NOT create independent SAR
acquisitions or train a detector. Preserve all original manual annotations.
Run from S2-ShipNet-Code with its verified WSL virtual environment.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import shutil
import traceback
import uuid

TEACHER = Path('results/stage2_e2_v1/full/20261226T033031021745Z_0e98b88f/selected_map50/20261226T064636434618Z/best_map50_epoch035.pt')
TEACHER_SHA = 'ce4edbbf19f66e6841b2d20fe2e5b800a732e649a9940fcd8c9700f5c39e4a3b'
DATASET = Path('datasets/s2shipnet_final_v2')
ROOT_RESULTS = Path('results/stage2_e3_v1/sgplg_pilot')
SEED = 42
CONFIDENCES = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
SUPPORTS = (0.005, 0.02, 0.05, 0.10, 0.20)
MIN_PRECISION, MIN_RECALL = 0.85, 0.80
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]


def image_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def percentile_norm(a, low, high):
    import numpy as np
    lo, hi = np.percentile(a, [low, high])
    if hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a-lo)/(hi-lo), 0, 1).astype(np.float32)


def make_view(parent, rng):
    import numpy as np
    from PIL import Image
    with Image.open(parent) as img:
        require(img.width > 0 and img.height > 0, f'Invalid image dimensions: {parent}')
        require(img.mode in ('L', 'RGB', 'RGBA', 'P'), f'Unsupported SAR image mode: {img.mode}: {parent}')
        x = np.asarray(img.convert('L'), dtype=np.float32)/255.0
    # Intensity changes only; geometry and YOLO target coordinates are unchanged.
    gamma = float(rng.uniform(0.92, 1.08))
    gain = float(rng.uniform(0.97, 1.03))
    sigma = float(rng.uniform(0.035, 0.075))
    speckle = np.exp(rng.normal(-0.5*sigma*sigma, sigma, x.shape)).astype(np.float32)
    y = np.clip(gain*np.power(x, gamma)*speckle, 0, 1)
    return np.rint(y*255).astype(np.uint8), {'gamma': gamma, 'gain': gain, 'speckle_sigma': sigma,
        'width': int(x.shape[1]), 'height': int(x.shape[0]), 'geometry_changed': False}


def saliency_and_regions(encoder, view):
    import numpy as np
    import cv2
    import torch
    # The saved view and teacher input retain the original geometry.
    # SAME requires a fixed grid; use a normalized-coordinate saliency plane.
    # Teacher xyxyn and parent YOLO labels refer to the same normalized plane.
    plane = view.astype(np.float32)
    if plane.shape != (1024,1024):
        interpolation = cv2.INTER_AREA if min(plane.shape) >= 1024 else cv2.INTER_LINEAR
        plane = cv2.resize(plane, (1024,1024), interpolation=interpolation)
    x = torch.from_numpy(np.ascontiguousarray(plane)).to('cuda:0', dtype=torch.float32)[None,None]/255.0
    with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
        dense = encoder(x.contiguous())
        require(tuple(dense.shape) == (1,192,64,64), f'Unexpected SAME dense shape: {tuple(dense.shape)}')
        require(torch.isfinite(dense).all().item(), 'Nonfinite SAME features')
        energy = torch.linalg.vector_norm(dense.float(), dim=1)[0].cpu().numpy()
    feature = cv2.resize(percentile_norm(energy, 2, 98), (1024,1024), interpolation=cv2.INTER_LINEAR)
    intensity = percentile_norm(plane, 1, 99.5)
    # New teacher-assisted SGPLG profile: existing Stage-1 features + SAR intensity.
    saliency = np.clip(0.25*feature + 0.75*intensity, 0, 1).astype(np.float32)
    mask = (saliency > 0.45).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    n, regions, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = (stats[:,cv2.CC_STAT_AREA] >= 4) & (stats[:,cv2.CC_STAT_AREA] <= 0.25*1024*1024)
    keep[0] = False
    accepted = keep[regions]
    return saliency, accepted, int(keep.sum())


def teacher_candidates(teacher, view, saliency, region_mask):
    import numpy as np
    bgr = np.ascontiguousarray(np.repeat(view[:,:,None],3,axis=2))
    results = teacher.predict(source=bgr, imgsz=1024, device=0, conf=0.05, iou=0.70,
                              max_det=300, rect=False, half=False, verbose=False, save=False)
    require(len(results)==1 and tuple(results[0].orig_shape)==tuple(view.shape), 'Unexpected teacher prediction shape')
    require(saliency.shape==region_mask.shape==(1024,1024), 'Unexpected saliency plane shape')
    boxes = results[0].boxes
    if boxes is None or len(boxes)==0:
        return []
    coords = boxes.xyxyn.detach().cpu().numpy()
    confidence = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy()
    candidates=[]
    for xyxy, score, category in zip(coords,confidence,classes):
        require(int(category)==0, 'Unexpected teacher class')
        b = np.clip(xyxy.astype(np.float64),0,1)
        x1,y1,x2,y2 = map(float,b)
        if x2<=x1 or y2<=y1 or not np.isfinite(b).all() or not np.isfinite(score):
            continue
        xa,ya = max(0,int(np.floor(x1*1024))),max(0,int(np.floor(y1*1024)))
        xb,yb = min(1024,int(np.ceil(x2*1024))),min(1024,int(np.ceil(y2*1024)))
        if xb<=xa or yb<=ya:continue
        mean_saliency=float(saliency[ya:yb,xa:xb].mean())
        support=float(region_mask[ya:yb,xa:xb].mean())
        candidates.append({'xyxy':[x1,y1,x2,y2], 'teacher_confidence':float(score),
                           'mean_saliency':mean_saliency, 'region_support':support,
                           'score':float(score)*(0.5+0.5*mean_saliency)})
    return candidates


def generate(root, count, calibration):
    import numpy as np
    import torch
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO
    from s2shipnet_stage2_e1_v1.scripts.common import verify_inputs, load_encoder_export
    from s2shipnet_stage2_e1_v1.models.e1 import TransferredSAME
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime
    require(count>calibration>=16 and count-calibration>=16, 'Use at least 16 images in both calibration and diagnostic groups')
    run = root/ROOT_RESULTS/stamp();run.mkdir(parents=True,exist_ok=False)
    print('E3 SGPLG GENERATION RUN:',run,flush=True)
    try:
        require(torch.cuda.is_available() and torch.__version__=='2.7.1+cu128', 'Verified CUDA environment required')
        require(ultralytics.__version__=='8.4.257', 'Ultralytics version changed')
        require(sha(root/TEACHER)==TEACHER_SHA, 'E2 teacher checkpoint hash differs')
        save_runtime(run)
        records, provenance=verify_inputs(root)
        write_json(run/'base_provenance.json',provenance)
        shutil.copy2(Path(__file__).resolve(),run/'generation_source.py')
        script_sha=sha(Path(__file__).resolve())
        # All parent records must match the canonical, verified training split by SHA256.
        real_by_hash={}
        for rec in records:
            if rec['source_type']=='real':
                h=sha(rec['path'])
                require(h not in real_by_hash,'Duplicate real training parent')
                real_by_hash[h]=str(rec['record_id'])
        train_images=image_files(root/DATASET/'train/images')
        parent_by_hash={sha(p):p for p in train_images}
        require(len(parent_by_hash)==1604,'Training pool count changed')
        require(set(real_by_hash)<=set(parent_by_hash),'Real parents not in canonical training pool')
        require(len(real_by_hash)>=count,f'Only {len(real_by_hash)} eligible real parents')
        # Exact duplicate check only; never feed holdout images into either encoder or teacher.
        forbidden=set(parent_by_hash)
        for split in ('val','test'):
            forbidden.update(sha(p) for p in image_files(root/DATASET/split/'images'))
        rng=np.random.default_rng(SEED)
        keys=sorted(real_by_hash); selected=rng.permutation(len(keys))[:count]
        views=run/'views/images';views.mkdir(parents=True,exist_ok=False)
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        teacher=YOLO(str(root/TEACHER))
        require(type(teacher.model) is E2DetectionModel,'Teacher is not the verified E2 model')
        encoder=TransferredSAME.from_export(load_encoder_export(root)).cuda().float().eval()
        items=[]; seen=set(forbidden)
        for i,index in enumerate(selected):
            key=keys[int(index)]; parent=parent_by_hash[key]
            item_rng=np.random.default_rng(np.random.SeedSequence([SEED,i,773]))
            view,transform=make_view(parent,item_rng)
            name=f'e3_view_{i+1:04d}.png';dst=views/name
            with dst.open('xb') as f:Image.fromarray(view).save(f,format='PNG')
            view_sha=sha(dst)
            require(view_sha not in seen,'Duplicate generated view or overlap with base split')
            seen.add(view_sha)
            saliency,region_mask,regions=saliency_and_regions(encoder,view)
            preds=teacher_candidates(teacher,view,saliency,region_mask)
            # Parent annotations are not parsed for this generation operation.
            items.append({'id':dst.stem,'partition':'calibration' if i<calibration else 'diagnostic',
                          'parent_record_id':real_by_hash[key], 'parent_path':str(parent.relative_to(root)),
                          'parent_sha256':key, 'view_path':str(dst.relative_to(root)),
                          'view_sha256':view_sha, 'photometric_transform':transform,
                          'region_components':regions,'candidates':preds})
            if (i+1)%8==0 or i+1==count:print(f'{i+1}/{count} views | {len(preds)} teacher candidates in last view',flush=True)
        write_json(run/'generation_manifest.json',items)
        write_json(run/'generation_report.json', {'status':'PASSED','views':count,'calibration':calibration,
            'diagnostic':count-calibration,'real_training_parents':len(real_by_hash),
            'teacher_sha256':TEACHER_SHA,'source_sha256':script_sha,'original_provenance_sha256':sha(run/'base_provenance.json'),
            'manifest_sha256':sha(run/'generation_manifest.json'),'generated_views_are_independent_acquisitions':False,
            'parent_labels_parsed_for_generation':False,'detector_training_performed':False,
            'val_test_images_used_for_inference':False,'seed':SEED,
            'image_geometry':'Native image dimensions preserved; teacher uses native view; SAME saliency computed on normalized 1024x1024 grid',
            'saliency':{'feature_weight':0.25,'intensity_weight':0.75,'threshold':0.45,'open_kernel':2,'close_kernel':3},
            'note':'Real training-parent photometric views; not a new independent unlabeled acquisition pool. Provenance audits may inspect original dataset inventory.'})
        print('E3 SGPLG GENERATION COMPLETE:',run,flush=True)
        print(f'Next: python {Path(__file__).name} evaluate --generation-run {run.relative_to(root)}',flush=True)
    except BaseException as exc:
        write_json(run/'generation_failure.json',{'status':'FAILED','error':repr(exc),'traceback':traceback.format_exc()})
        raise


def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=w*h;area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    return inter/max(area_a+area_b-inter,1e-12)


def load_parent_gt(path):
    gt=[]
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        parts=line.split();require(len(parts)==5,f'Invalid YOLO annotation in {path}')
        c,cx,cy,w,h=map(float,parts);require(c==0 and w>0 and h>0,f'Invalid label: {path}')
        b=[cx-w/2,cy-h/2,cx+w/2,cy+h/2]
        require(min(b)>=-1e-5 and max(b)<=1+1e-5,f'Out-of-bounds parent annotation: {path}')
        b=[max(0,min(1,x)) for x in b];gt.append(b)
    return gt


def filtered(item, conf, support, teacher_only=False):
    preds=[p for p in item['candidates'] if p['teacher_confidence']>=conf and
           (teacher_only or p['region_support']>=support)]
    return sorted(preds,key=lambda p:p['teacher_confidence'] if teacher_only else p['score'],reverse=True)


def evaluate_profile(items, truths, conf, support, teacher_only=False):
    tp=fp=fn=0;predicted=0
    for item in items:
        gt=truths[item['id']]; matched=set();pred=filtered(item,conf,support,teacher_only)
        predicted+=len(pred)
        for p in pred:
            remaining=[(iou(p['xyxy'],b),j) for j,b in enumerate(gt) if j not in matched]
            best=max(remaining,default=(0,-1))
            if best[0]>=0.5:tp+=1;matched.add(best[1])
            else:fp+=1
        fn+=len(gt)-len(matched)
    precision=tp/(tp+fp) if tp+fp else 0.0;recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {'teacher_confidence':conf,'min_region_support':support,'teacher_only':teacher_only,
            'images':len(items),'predicted_boxes':predicted,'tp':tp,'fp':fp,'fn':fn,
            'precision':precision,'recall':recall,'f1':f1,'iou':0.5}


def passes(p):return p['precision']>=MIN_PRECISION and p['recall']>=MIN_RECALL


def select(rows):
    eligible=[r for r in rows if passes(r)]
    return max(eligible or rows,key=lambda r:(r['f1'],r['precision'],r['recall']))


def evaluate(root,generation):
    run=(root/generation).resolve();require(run.parent==(root/ROOT_RESULTS).resolve(),'Invalid generation directory')
    report=read_json(run/'generation_report.json');require(report['status']=='PASSED','Generation did not complete')
    require(report['source_sha256']==sha(Path(__file__).resolve()),'Generation/evaluation source mismatch')
    require(report['manifest_sha256']==sha(run/'generation_manifest.json'),'Manifest hash mismatch')
    require(report['teacher_sha256']==TEACHER_SHA and sha(root/TEACHER)==TEACHER_SHA,'Teacher hash changed')
    items=read_json(run/'generation_manifest.json');require(len(items)==report['views'],'View count mismatch')
    out=run/'evaluation'/stamp();out.mkdir(parents=True,exist_ok=False)
    print('E3 SGPLG EVALUATION:',out,flush=True)
    try:
        from PIL import Image
        truths={}; parents=set(); view_hashes=set()
        expected_parent=(root/DATASET/'train/images').resolve()
        for item in items:
            parent=(root/item['parent_path']).resolve();view=(root/item['view_path']).resolve()
            require(parent.parent==expected_parent,'Parent outside canonical train split')
            require(view.parent==(run/'views/images').resolve(),'View outside generation run')
            require(sha(parent)==item['parent_sha256'] and sha(view)==item['view_sha256'],'Image hash changed')
            with Image.open(parent) as parent_img, Image.open(view) as view_img:
                require(parent_img.size==view_img.size, 'Generated view changed native geometry')
                require(view_img.size==(item['photometric_transform']['width'],
                                        item['photometric_transform']['height']), 'Recorded dimensions mismatch')
            require(item['parent_sha256'] not in parents and item['view_sha256'] not in view_hashes,'Duplicate item')
            parents.add(item['parent_sha256']);view_hashes.add(item['view_sha256'])
            # Ground truth is opened only now, after all pseudo-label candidates exist.
            truths[item['id']]=load_parent_gt(expected_parent.parent/'labels'/(parent.stem+'.txt'))
        calib=[i for i in items if i['partition']=='calibration'];diag=[i for i in items if i['partition']=='diagnostic']
        require(len(calib)==report['calibration'] and len(diag)==report['diagnostic'],'Unexpected partition counts')
        grid=[evaluate_profile(calib,truths,c,s) for c in CONFIDENCES for s in SUPPORTS]
        choice=select(grid)
        teacher_grid=[evaluate_profile(calib,truths,c,0,True) for c in CONFIDENCES]
        teacher_choice=select(teacher_grid)
        diagnostic=evaluate_profile(diag,truths,choice['teacher_confidence'],choice['min_region_support'])
        teacher_diag=evaluate_profile(diag,truths,teacher_choice['teacher_confidence'],0,True)
        same_conf_teacher_diag=evaluate_profile(diag,truths,choice['teacher_confidence'],0,True)
        passed=passes(choice) and passes(diagnostic)
        output={'status':'PASSED' if passed else 'FAILED_QUALITY_GATE','selection_metric':'calibration F1 among profiles passing precision/recall floors; fallback diagnostic only',
                'quality_gate':{'precision_min':MIN_PRECISION,'recall_min':MIN_RECALL,'iou':0.5},
                'selected_calibration':choice,'selected_diagnostic':diagnostic,
                'teacher_only_calibration':teacher_choice,'teacher_only_diagnostic':teacher_diag,
                'teacher_only_at_selected_confidence_diagnostic':same_conf_teacher_diag,
                'all_calibration_profiles':grid,'teacher_only_calibration_profiles':teacher_grid,
                'training_pool_diagnostic_only':True,'independent_validation_or_test_result':False,
                'detector_training_performed':False,'pseudo_labels_released':False,
                'generated_views_are_independent_acquisitions':False}
        if passed:
            # Release only diagnostic views, using the locked filter. Do not filter individual images using ground truth.
            label_dir=out/'pseudo_labels';label_dir.mkdir(exist_ok=False)
            rows=[];details=[]
            for item in diag:
                pred=filtered(item,choice['teacher_confidence'],choice['min_region_support'])
                if not pred:continue  # Never treat a no-prediction view as a negative training image.
                label=label_dir/(item['id']+'.txt')
                with label.open('x',encoding='utf-8') as f:
                    for p in pred:
                        x1,y1,x2,y2=p['xyxy']
                        f.write(f'0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}\n')
                rows.append({'image':item['view_path'],'label':str(label.relative_to(root)),
                             'image_sha256':item['view_sha256'],'label_sha256':sha(label),
                             'parent_record_id':item['parent_record_id'],'parent_sha256':item['parent_sha256'],
                             'num_pseudo_boxes':len(pred)})
                details.append({'id':item['id'],'accepted_pseudo_boxes':pred})
            require(rows,'Quality passed but no pseudo-label views released')
            with (out/'approved_pseudo_manifest.csv').open('x',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            write_json(out/'approved_pseudo_confidences.json',details)
            output.update({'pseudo_labels_released':True,'released_views':len(rows),
                           'released_boxes':sum(r['num_pseudo_boxes'] for r in rows),
                           'approved_manifest':str((out/'approved_pseudo_manifest.csv').relative_to(root)),
                           'approved_manifest_sha256':sha(out/'approved_pseudo_manifest.csv')})
        write_json(out/'evaluation_report.json',output)
        summary={k:v for k,v in output.items() if k not in ('all_calibration_profiles','teacher_only_calibration_profiles')}
        print(json.dumps(summary,indent=2),flush=True)
        print('E3 SGPLG REPORT:',out/'evaluation_report.json',flush=True)
        if not passed:print('QUALITY GATE FAILED — do not train E3 on these pseudo-labels.',flush=True)
    except BaseException as exc:
        write_json(out/'evaluation_failure.json',{'status':'FAILED','error':repr(exc),'traceback':traceback.format_exc()})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['generate','evaluate']);p.add_argument('--views',type=int,default=256)
    p.add_argument('--calibration',type=int,default=64);p.add_argument('--generation-run',type=Path)
    a=p.parse_args();root=Path.cwd().resolve()
    require((root/DATASET/'train/images').is_dir(),'Run from the S2-ShipNet-Code project root')
    if a.mode=='generate':generate(root,a.views,a.calibration)
    elif a.generation_run:evaluate(root,a.generation_run)
    else:p.error('--generation-run is required for evaluate')


if __name__=='__main__':main()
