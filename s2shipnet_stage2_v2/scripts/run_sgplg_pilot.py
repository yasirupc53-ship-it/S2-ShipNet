"""Generate pseudo-labels without labels; evaluate in a separate explicit command."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time
import traceback
import uuid
import numpy as np
from ..models.sgplg import saliency_maps,candidates
from .metrics import measure

PACKAGE=Path(__file__).resolve().parents[1]
STAGE1=Path('results/stage1_v2/full/20261225T102914Z_e98aef48')
TRANSFER=Path('results/stage2_v1/transfer_verification/20261225T163234Z_7c82a66c/transfer_report.json')
ENCODER_SHA='d796efda7119e2b402f0ead46e6656433177efcb5e033eb1392a0a8fc23ea68a'
CHECKPOINT_SHA='6177eb5c7b23273ee24c741c844ae83baf246054bf98ae0c41a9da93bcc7f9a5'


def run_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]


def write_json(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.write('\n')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def source_digest(package):
    h=hashlib.sha256()
    for p in sorted(package.rglob('*.py')):
        h.update(p.relative_to(package).as_posix().encode());h.update(p.read_bytes())
    return h.hexdigest()


def load_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def validate_config(c):
    if c['image_size']!=1024 or c['evaluation_iou']!=0.5:
        raise ValueError('Pilot requires verified resolution and IoU 0.50')
    names=set()
    for p in c['profiles']:
        if not re.fullmatch(r'[a-zA-Z0-9_]+',p['name']) or p['name'] in names:
            raise ValueError('Invalid profile name')
        names.add(p['name'])
        if not (0<=p['feature_weight']<=1 and 0<p['threshold']<1 and
            p['opening'] in (1,3,5) and p['closing'] in (1,3,5,7)):
            raise ValueError('Invalid saliency profile')
    if not any(p['feature_weight']>0 for p in c['profiles']):
        raise ValueError('No SAME-based SGPLG profiles')
    return c


def sample_records(records,c):
    rng=random.Random(c['seed'])
    real=sorted((r for r in records if r['source_type']=='real'),key=lambda r:r['record_id'])
    syn=sorted((r for r in records if r['source_type']=='synthetic'),key=lambda r:r['record_id'])
    rng.shuffle(real);rng.shuffle(syn)
    a,b,d=(c[k] for k in ('real_calibration','real_diagnostic','synthetic_diagnostic'))
    if min(a,b,d)<1 or a+b>len(real) or d>len(syn):
        raise ValueError('Invalid sample counts')
    selected=[(r,'real_calibration') for r in real[:a]]+[(r,'real_diagnostic') for r in real[a:a+b]]+[(r,'synthetic_diagnostic') for r in syn[:d]]
    for record,_ in selected:
        if not re.fullmatch(r'[a-zA-Z0-9_.-]+',record['record_id']):
            raise ValueError('Unsafe record ID')
    return selected


def generate(root):
    import torch
    import cv2
    from s2shipnet_stage1_architecture_v2.scripts.data import read_pool,load_array
    from s2shipnet_stage1_architecture_v2.scripts.common import runtime_info,save_runtime
    from s2shipnet_stage2_v1.models.encoder import TransferredSAME
    from s2shipnet_stage2_v1.scripts.provenance import audit_run
    from s2shipnet_stage2_v1.tests.verify_transfer import package_hash
    run=root/'results/stage2_v2/sgplg_pilot'/run_id()
    run.mkdir(parents=True,exist_ok=False)
    print('SGPLG PILOT RUN:',run,flush=True)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('Verified WSL CUDA environment required')
        if shutil.disk_usage(run).free<3*1024**3:
            raise RuntimeError('Need at least 3 GiB free for maps/features and reports')
        config=validate_config(load_json(PACKAGE/'configs/sgplg_pilot.json'))
        # Retain a standalone snapshot of the new source and pilot settings.
        shutil.copytree(PACKAGE,run/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        write_json(run/'config.json',config)
        save_runtime(run)
        provenance=audit_run(root,root/STAGE1,ENCODER_SHA,CHECKPOINT_SHA)
        transfer=load_json(root/TRANSFER)
        if not (transfer['status']=='PASSED' and transfer['provenance']==provenance and
            transfer['stage2_source_sha256']==package_hash() and transfer['labels_opened'] is False and
            transfer['pretrained_tensors']==51 and transfer['pretrained_parameters']==1880832):
            raise RuntimeError('Transfer gate mismatch')
        export=torch.load(root/STAGE1/'encoder_final.pt',map_location='cpu',weights_only=True)
        if export['fingerprints']!=provenance['fingerprints']:
            raise RuntimeError('Export fingerprint mismatch')
        encoder=TransferredSAME.from_export(export).cuda().eval()
        encoder.requires_grad_(False)
        del export
        torch.manual_seed(config['seed']); torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        cv2.setNumThreads(1)
        records=read_pool(root,verify_hashes=True)
        selected=sample_records(records,config)
        selected_meta=[{'record_id':r['record_id'],'group':g,'path':r['path'].relative_to(root).as_posix(),
                        'sha256':sha(r['path']),'width':r['width'],'height':r['height']} for r,g in selected]
        write_json(run/'selection.json',selected_meta)
        write_json(run/'provenance.json',{'stage1':provenance,'transfer_report_sha256':sha(root/TRANSFER),
            'stage2_v2_source_sha256':source_digest(PACKAGE),'runtime':runtime_info(), 'opencv':cv2.__version__})
        maps=run/'maps'; maps.mkdir()
        start=time.perf_counter()
        with (run/'predictions.jsonl').open('x',encoding='utf-8') as out, torch.inference_mode():
            for i,(record,group) in enumerate(selected,1):
                x=load_array(record,1024)
                dense=encoder(torch.from_numpy(x).unsqueeze(0).cuda()).float().cpu().numpy()[0]
                feature,intensity=saliency_maps(x[0],dense)
                # Exact float32 dense features and saliency components retained for replay.
                np.savez_compressed(maps/(record['record_id']+'.npz'),dense=dense,feature=feature,intensity=intensity)
                pred={p['name']:candidates(feature,intensity,p,config) for p in config['profiles']}
                out.write(json.dumps({'record_id':record['record_id'],'group':group,'predictions':pred},allow_nan=False)+'\n');out.flush()
                if i%8==0 or i==len(selected):
                    print(f'{i}/{len(selected)} images | {time.perf_counter()-start:.1f}s',flush=True)
        write_json(run/'generation_report.json',{'status':'PASSED','images':len(selected),
            'training_images_hash_verified':len(records),'profiles':len(config['profiles']),
            'labels_opened':False,'optimizer_updates':0,'val_test_images_used':False,
            'prediction_sha256':sha(run/'predictions.jsonl'),'selection_sha256':sha(run/'selection.json'),
            'config_sha256':sha(run/'config.json'),'seconds':time.perf_counter()-start})
        print('SGPLG GENERATION COMPLETE:',run,flush=True)
        print('No annotation files opened. Run evaluate separately.',flush=True)
    except BaseException as e:
        write_json(run/'generation_failure.json',{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
        raise


def read_labels(path):
    boxes=[]
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip(): continue
            fields=line.split()
            if len(fields)!=5 or fields[0]!='0':
                raise ValueError(f'Expected single-class YOLO annotation: {path}')
            x,y,w,h=map(float,fields[1:]); box=[x-w/2,y-h/2,x+w/2,y+h/2]
            if not all(np.isfinite(box)) or w<=0 or h<=0 or min(box)<-1e-4 or max(box)>1.0001:
                raise ValueError(f'Invalid annotation geometry: {path}')
            boxes.append([float(np.clip(v,0,1)) for v in box])
    return boxes


def save_overlay(path,record,boxes,targets):
    from PIL import Image,ImageDraw
    from s2shipnet_stage1_architecture_v2.scripts.data import load_array
    a=load_array(record,1024)[0]
    im=Image.fromarray(np.rint(a*255).astype(np.uint8)).convert('RGB')
    draw=ImageDraw.Draw(im)
    for box in targets:
        draw.rectangle([round(float(v)*1023) for v in box],outline='#00ff75',width=2)
    for b in boxes:
        draw.rectangle([round(float(v)*1023) for v in b['xyxy']],outline='#ff9b22',width=2)
    im.save(path)


def evaluate(root,generation):
    from s2shipnet_stage1_architecture_v2.scripts.data import read_pool,resolve_image,MANIFEST
    gen=(root/generation).resolve()
    if gen.parent!=(root/'results/stage2_v2/sgplg_pilot').resolve():
        raise ValueError('Expected a local SGPLG generation run')
    out=gen/'evaluation'/run_id();out.mkdir(parents=True,exist_ok=False)
    try:
        report=load_json(gen/'generation_report.json')
        if report['status']!='PASSED' or report['labels_opened'] is not False:
            raise ValueError('Generation gate did not pass')
        for name,key in [('predictions.jsonl','prediction_sha256'),('selection.json','selection_sha256'),('config.json','config_sha256')]:
            if sha(gen/name)!=report[key]: raise ValueError(f'Changed artifact: {name}')
        c=validate_config(load_json(gen/'config.json'))
        if source_digest(PACKAGE)!=load_json(gen/'provenance.json')['stage2_v2_source_sha256']:
            raise ValueError('SGPLG code changed after generation; preserve the original version for evaluation')
        records=read_pool(root,verify_hashes=True)
        lookup={r['record_id']:r for r in records}
        expected_group={r['record_id']:g for r,g in sample_records(records,c)}
        selected=load_json(gen/'selection.json')
        if len(selected)!=len(expected_group) or {r['record_id']:r['group'] for r in selected}!=expected_group:
            raise ValueError('Selection mismatch')
        rows={}
        with (gen/'predictions.jsonl').open() as f:
            for line in f:
                row=json.loads(line);rid=row['record_id']
                if rid in rows or expected_group.get(rid)!=row['group']:
                    raise ValueError('Duplicate or unexpected prediction ID')
                if set(row['predictions'])!={p['name'] for p in c['profiles']}:
                    raise ValueError('Profiles mismatch')
                rows[rid]=row
        if set(rows)!=set(expected_group): raise ValueError('Incomplete prediction set')
        with (root/MANIFEST).open(encoding='utf-8-sig',newline='') as f:
            manifest={r['record_id']:r for r in csv.DictReader(f)}
        gt={};label_meta=[]
        for s in selected:
            rid=s['record_id'];r=lookup[rid]
            if sha(r['path'])!=s['sha256']: raise ValueError(f'Changed selected image {rid}')
            label=resolve_image(manifest[rid]['label_path'],root)
            expected=r['path'].parent.parent/'labels'/(r['path'].stem+'.txt')
            if label!=expected.resolve() or not label.is_file():
                raise ValueError(f'Unexpected/missing training label for {rid}: {label}')
            gt[rid]=read_labels(label)
            label_meta.append({'record_id':rid,'label_path':label.relative_to(root).as_posix(),'sha256':sha(label)})
        write_json(out/'training_annotation_hashes.json',label_meta)
        def stats(profile,group):
            ids=[rid for rid,g in expected_group.items() if g==group]
            return measure({rid:rows[rid]['predictions'][profile] for rid in ids},{rid:gt[rid] for rid in ids},c['evaluation_iou'])
        calib={p['name']:stats(p['name'],'real_calibration') for p in c['profiles']}
        # Selection only on calibration samples; intensity-only profiles are controls.
        eligible=[p['name'] for p in c['profiles'] if p['feature_weight']>0]
        rank=lambda name:(calib[name]['f1'],calib[name]['ap50'],calib[name]['precision'])
        winner=max(eligible,key=rank)
        controls=[p['name'] for p in c['profiles'] if p['feature_weight']==0]
        control=max(controls,key=rank) if controls else None
        metrics=[{'profile':p,'group':'real_calibration',**m} for p,m in calib.items()]
        for chosen in [winner]+([control] if control else []):
            for g in ('real_diagnostic','synthetic_diagnostic'):
                metrics.append({'profile':chosen,'group':g,**stats(chosen,g)})
        with (out/'metrics.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
        # Confidence-preserving normalized proposed labels, never write to original label folders.
        selected_predictions={rid:rows[rid]['predictions'][winner] for rid in rows}
        write_json(out/'selected_pseudo_labels.json',selected_predictions)
        overlay=out/'overlays';overlay.mkdir()
        for g in ('real_diagnostic','synthetic_diagnostic'):
            ids=[rid for rid,v in expected_group.items() if v==g][:8]
            for rid in ids:
                save_overlay(overlay/(rid+'.png'),lookup[rid],selected_predictions[rid],gt[rid])
        summary={'status':'PASSED','selected_same_profile':winner,'selected_intensity_control':control,
            'selection_metric':'real calibration F1 at IoU 0.50, then AP50, then precision',
            'selected_calibration':calib[winner], 'selected_real_diagnostic':stats(winner,'real_diagnostic'),
            'selected_synthetic_diagnostic':stats(winner,'synthetic_diagnostic'),
            'all_profiles_calibration':calib,'val_test_images_used':False,
            'training_labels_opened_only_during_evaluation':True,'detector_training_performed':False,
            'note':'Training-pool diagnostic only, not independent scene/test evaluation. Manual annotations remain authoritative. No pseudo-label quality threshold is presumed passed.'}
        if control:
            summary['control_real_diagnostic']=stats(control,'real_diagnostic')
            summary['control_synthetic_diagnostic']=stats(control,'synthetic_diagnostic')
        write_json(out/'evaluation_report.json',summary)
        print(json.dumps(summary,indent=2));print('SGPLG PILOT EVALUATED:',out,flush=True)
    except BaseException as e:
        write_json(out/'evaluation_failure.json',{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['generate','evaluate'])
    parser.add_argument('--project-root',type=Path,default=Path.cwd())
    parser.add_argument('--generation-run',type=Path)
    args=parser.parse_args();root=args.project_root.resolve()
    if args.mode=='generate': generate(root)
    elif args.generation_run: evaluate(root,args.generation_run)
    else: parser.error('--generation-run is required for evaluate')

if __name__=='__main__': main()
