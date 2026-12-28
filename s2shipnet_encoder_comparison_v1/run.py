"""Prepare an immutable real-only comparison; run pilots and 100-epoch training."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from s2shipnet_stage2_e1_v1.scripts.common import (BASELINE, PILOT, STAGE1, require, sha,
    js, save_json, verify_inputs, load_encoder_export)

PACKAGE = Path(__file__).resolve().parent
RESULTS = Path('results/encoder_comparison_v1')
DATASET = Path('datasets/s2shipnet_final_v2')
EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
CORE = ('cnn', 'resnet50', 'swin_t', 'same_random')
VARIANTS = CORE + ('same_pretrained',)
SETTINGS = dict(imgsz=1024, batch=4, device=0, workers=2, seed=42, deterministic=True,
    optimizer='AdamW', lr0=.001, lrf=.01, momentum=.937, weight_decay=.0005,
    warmup_epochs=3., warmup_momentum=.8, warmup_bias_lr=.1, cos_lr=False,
    patience=0, nbs=64, box=7.5, cls=.5, dfl=1.5, amp=True, pretrained=True,
    rect=False, fraction=1., translate=.1, scale=.5, fliplr=.5, flipud=0.,
    hsv_h=0., hsv_s=0., hsv_v=0., degrees=0., shear=0., perspective=0.,
    mosaic=0., mixup=0., cutmix=0., copy_paste=0., close_mosaic=10,
    save=True, save_period=1, plots=True, val=True, split='val', cache=False,
    exist_ok=False, resume=False)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]


def source_digest():
    h = hashlib.sha256()
    for p in sorted(PACKAGE.glob('*.py')):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def runtime_check():
    import torch, torchvision, ultralytics
    require(torch.cuda.is_available(), 'CUDA required')
    require(ultralytics.__version__ == '8.4.257', 'Use verified Ultralytics 8.4.257')
    require(torch.__version__ == '2.7.1+cu128', 'Use verified torch 2.7.1+cu128')
    return dict(torch=torch.__version__, torchvision=torchvision.__version__,
                ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0))


def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)


def choose_real(records, image_paths):
    # Select exactly authoritative real-training records by content, not filenames.
    hashes = {sha(r['path']) for r in records if r['source_type'] == 'real'}
    require(len(hashes) == 676, 'Expected 676 authoritative real training images')
    chosen = [(p, sha(p)) for p in image_paths]
    chosen = [(p, digest) for p, digest in chosen if digest in hashes]
    require(len(chosen) == 676 and {s for _, s in chosen} == hashes, 'Real split content mismatch')
    return chosen


def prepare(root):
    import yaml
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime
    suite = root/RESULTS/stamp(); suite.mkdir(parents=True, exist_ok=False)
    print('ENCODER COMPARISON SUITE:', suite, flush=True)
    try:
        save_json(suite/'runtime.json', runtime_check())
        save_runtime(suite)
        print("Verifying original E0, Stage 1 and dataset provenance; please wait...",flush=True)
        records, provenance = verify_inputs(root)
        save_json(suite/'original_provenance.json', provenance)
        shutil.copytree(PACKAGE, suite/'source_snapshot', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        # Confirm key known settings against the completed baseline.
        baseline_args = yaml.safe_load((root/BASELINE/'training/args.yaml').read_text())
        for k in ('imgsz','batch','seed','optimizer','lr0','lrf','momentum','weight_decay','warmup_epochs',
                  'warmup_momentum','warmup_bias_lr','nbs','box','cls','dfl','mosaic','mixup','translate','scale','fliplr','amp'):
            require(baseline_args[k] == SETTINGS[k], f'Baseline protocol mismatch: {k}')
        shutil.copy2(root/BASELINE/'training/args.yaml', suite/'original_baseline_args.yaml')
        init = root/PILOT/'initial_weights.pt'
        shutil.copy2(init, suite/'initial_weights.pt')
        require(sha(suite/'initial_weights.pt') == provenance['initial_yolo_sha256'], 'Initialization copy mismatch')
        selected = choose_real(records, images(root/DATASET/'train/images'))
        val = [(p,sha(p)) for p in images(root/DATASET/'val/images')]
        require(len(val)==149, 'Invalid validation count')
        rows=[]
        # Physical copies ensure Ultralytics caches cannot modify the original dataset.
        for split, pairs in [('train',selected),('val',val)]:
            imdir=suite/'dataset'/split/'images'; lbdir=imdir.parent/'labels'
            imdir.mkdir(parents=True); lbdir.mkdir()
            require(len({p.stem for p,_ in pairs})==len(pairs), f'Duplicate stems in {split}')
            print(f'Copying and verifying {len(pairs)} {split} images...',flush=True)
            for count,(p,digest) in enumerate(pairs,1):
                if count % 100 == 0: print(f'{split}: {count}/{len(pairs)}',flush=True)
                label=root/DATASET/split/'labels'/(p.stem+'.txt')
                require(label.is_file(), f'Missing label: {label}')
                ld=sha(label); out=imdir/p.name; ol=lbdir/label.name
                shutil.copy2(p,out); shutil.copy2(label,ol)
                require(sha(out)==digest and sha(ol)==ld,'Dataset copy mismatch')
                rows.append(dict(split=split, image=str(out.relative_to(suite)), label=str(ol.relative_to(suite)),
                                 image_sha256=digest,label_sha256=ld,original=str(p.relative_to(root))))
        require(len({r['image_sha256'] for r in rows})==825, 'Cross-split duplicate')
        with (suite/'dataset_manifest.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        # No test labels are loaded; no test images are used for fitting/selection.
        test_paths=images(root/DATASET/'test/images')
        require(len(test_paths)==147,'Invalid test count')
        test_hashes={str(p.relative_to(root)):sha(p) for p in test_paths}
        require(len(set(test_hashes.values()))==147 and not set(test_hashes.values()) & {r['image_sha256'] for r in rows},'Test overlap')
        save_json(suite/'reserved_test_image_hashes.json',test_hashes)
        data={'path':str(suite/'dataset'),'train':'train/images','val':'val/images','names':{0:'ship'},'nc':1}
        with (suite/'data.yaml').open('x') as f: yaml.safe_dump(data,f,sort_keys=False)
        save_json(suite/'protocol.json',dict(settings=SETTINGS,full_epochs=100,pilot_epochs=1,
            train_images=676,val_images=149,reserved_test_images=147,synthetic_images=0,pseudo_images=0,
            core_variants=list(CORE),extra_control='same_pretrained',branch_initialization='random in core; verified Stage 1 weights only in extra control',
            selection='highest validation mAP50; first epoch in a tie',source_sha256=source_digest(),
            dataset_manifest_sha256=sha(suite/'dataset_manifest.csv'),data_yaml_sha256=sha(suite/'data.yaml'),
            initial_yolo_sha256=sha(suite/'initial_weights.pt'),test_evaluated=False))
        save_json(suite/'prepared.json',{'status':'PASSED'})
        print('PREPARATION PASSED: 676 real train, 149 val, 147 reserved test',flush=True)
        print('NEXT: python -m s2shipnet_encoder_comparison_v1.run pilot --suite',suite.relative_to(root),'--encoder all',flush=True)
    except BaseException as e:
        save_json(suite/'preparation_failure.json',dict(error=repr(e),traceback=traceback.format_exc())); raise


def audit_suite(root,suite):
    require(suite.parent == (root/RESULTS).resolve(), 'Invalid comparison suite path')
    require(js(suite/'prepared.json')['status']=='PASSED','Incomplete prepare')
    cfg=js(suite/'protocol.json')
    require(cfg['source_sha256']==source_digest() and cfg['settings']==SETTINGS,'Source/settings changed')
    require(js(suite/'runtime.json')==runtime_check(),'Runtime changed')
    require(sha(suite/'dataset_manifest.csv')==cfg['dataset_manifest_sha256'] and
            sha(suite/'data.yaml')==cfg['data_yaml_sha256'] and sha(suite/'initial_weights.pt')==cfg['initial_yolo_sha256'],'Suite files changed')
    print('Rechecking copied train/val files; please wait...',flush=True)
    with (suite/'dataset_manifest.csv').open() as f: rows=list(csv.DictReader(f))
    for split,n in [('train',676),('val',149)]:
        records=[r for r in rows if r['split']==split]; require(len(records)==n,'Split count mismatch')
        require({p.resolve() for p in images(suite/'dataset'/split/'images')}=={(suite/r['image']).resolve() for r in records},'Image set changed')
        for r in records:
            require(sha(suite/r['image'])==r['image_sha256'] and sha(suite/r['label'])==r['label_sha256'],f"Dataset changed: {r['image']}")
    print('COMPARISON DATA AND PROVENANCE: PASSED',flush=True)


def pick(rows):
    require(rows and all(math.isfinite(float(r['metrics/mAP50(B)'])) for r in rows),'Invalid mAP50 data')
    return max(rows,key=lambda r:float(r['metrics/mAP50(B)']))


def train(root,suite,kind,variant):
    import torch
    from ultralytics import YOLO
    from .models import EncoderDetectionModel
    from .trainer import TRAINERS
    epochs=1 if kind=='pilot' else 100
    if kind=='full':
        pilots=sorted((suite/'pilot'/variant).glob('*/completion.json'))
        require(any(js(p).get('status')=='PASSED' and js(p).get('source_sha256')==source_digest() for p in pilots),f'Run successful pilot first: {variant}')
    run=suite/kind/variant/stamp(); run.mkdir(parents=True,exist_ok=False)
    print(kind.upper(),variant,run,flush=True)
    try:
        save_json(run/'run_config.json',dict(encoder=variant,epochs=epochs,settings=SETTINGS,
            source_sha256=source_digest(),protocol_sha256=sha(suite/'protocol.json')))
        model=YOLO(str(suite/'initial_weights.pt'))
        def check(trainer):
            m=trainer.model
            require(isinstance(m,EncoderDetectionModel) and m.encoder_variant==variant,'Wrong model instance')
            params=[(n,p) for n,p in m.named_parameters() if n.startswith(('same_encoder.','same_fusions.'))]
            ids={id(p) for g in trainer.optimizer.param_groups for p in g['params']}
            require(params and all(p.requires_grad and id(p) in ids for _,p in params),'Encoder missing from optimizer')
            if variant=='same_pretrained':
                expected=load_encoder_export(root)['encoder']; actual=m.same_encoder.state_dict()
                require(set(expected)==set(actual) and all(torch.equal(actual[k].detach().cpu(),v) for k,v in expected.items()),'Pretrained SAME mismatch')
            common_hash=hashlib.sha256()
            for name,tensor in sorted(m.state_dict().items()):
                if name.startswith(('model.','same_fusions.')):
                    common_hash.update(name.encode()); common_hash.update(str(tensor.dtype).encode())
                    common_hash.update(str(tuple(tensor.shape)).encode()); common_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            common_digest=common_hash.hexdigest()
            for prior in suite.glob('*/*/*/optimizer_verification.json'):
                if prior.parent==run or not (prior.parent/'completion.json').is_file(): continue
                require(js(prior)['common_initialization_sha256']==common_digest,'Common YOLO/fusion initialization differs from earlier completed run')
            save_json(run/'optimizer_verification.json',dict(status='PASSED',variant=variant,common_initialization_sha256=common_digest,
                branch_parameters=sum(p.numel() for p in m.same_encoder.parameters()),
                adapter_parameters=sum(p.numel() for p in m.same_fusions.parameters()),
                total_parameters=sum(p.numel() for p in m.parameters()),indices=list(m.same_layer_indices),channels=list(m.same_layer_channels)))
        model.add_callback('on_train_start',check)
        model.train(trainer=TRAINERS[variant],data=str(suite/'data.yaml'),project=str(run),name='training',epochs=epochs,**SETTINGS)
        with (run/'training/results.csv').open() as f:
            rows=[{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(f)]
        require(len(rows)==epochs and [int(float(r['epoch'])) for r in rows]==list(range(1,epochs+1)),'Epochs incomplete')
        best=pick(rows); ep=int(float(best['epoch']))
        weights=run/'training/weights'
        require(all((weights/f'epoch{i}.pt').is_file() for i in range(epochs)),'Periodic checkpoint missing')
        original=weights/f'epoch{ep-1}.pt'
        ckpt=torch.load(original,map_location='cpu',weights_only=False)
        require(ckpt['epoch']==ep-1,'Checkpoint epoch mismatch')
        cm=ckpt.get('ema'); cm=cm if cm is not None else ckpt['model']
        require(isinstance(cm,EncoderDetectionModel) and cm.encoder_variant==variant,'Checkpoint model mismatch')
        del ckpt,cm
        out=run/'selected_map50'; out.mkdir(); target=out/f'best_map50_epoch{ep:03d}.pt'; shutil.copy2(original,target)
        p=float(best['metrics/precision(B)']); r=float(best['metrics/recall(B)'])
        report=dict(status='PASSED',encoder=variant,source_sha256=source_digest(),training_epochs=epochs,
            selected_epoch=ep,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0,
            map50=float(best['metrics/mAP50(B)']),map50_95=float(best['metrics/mAP50-95(B)']),
            checkpoint=str(target),sha256=sha(target),test_evaluated=False)
        save_json(run/'completion.json',report)
        print(json.dumps(report,indent=2),flush=True)
    except BaseException as e:
        save_json(run/'failure.json',dict(error=repr(e),traceback=traceback.format_exc())); raise
    finally:
        torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','pilot','full'))
    parser.add_argument('--suite',type=Path)
    parser.add_argument('--encoder',choices=VARIANTS+('all','all_with_pretrained'),default='all')
    a=parser.parse_args(); root=Path.cwd().resolve()
    if a.mode=='prepare': return prepare(root)
    require(a.suite is not None,'--suite is required')
    suite=(root/a.suite).resolve(); audit_suite(root,suite)
    variants=CORE if a.encoder=='all' else VARIANTS if a.encoder=='all_with_pretrained' else (a.encoder,)
    for variant in variants:
        train(root,suite,a.mode,variant)
    print('COMPARISON '+a.mode.upper()+' COMPLETED',flush=True)

if __name__=='__main__': main()
