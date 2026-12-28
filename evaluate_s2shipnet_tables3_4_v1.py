"""Frozen-checkpoint independent SSTD test evaluation for Tables 3 and 4.

Run inside the existing S2-ShipNet-Code WSL project and verified venv.
No training, checkpoint rewriting, test-based checkpoint selection, or changes to
original datasets. First `prepare`, then `evaluate --run <printed path>`.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid
from datetime import datetime, timezone

ROOT = Path.cwd().resolve()
SUITE = Path('results/encoder_comparison_v1/20261226T113106226646Z_4c33b00b')
CANONICAL = Path('datasets/s2shipnet_final_v2')
RESULTS = Path('results/independent_test_tables3_4_v1')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

# Fixed before independent test evaluation. Paths and hashes from the completed
# training reports, with selection based exclusively on highest validation mAP50.
MODELS = [
    ('Table3', 'E0', 'YOLOv12n baseline', 300, 34,
     'results/baseline_yolo12n/full/20261225T171119290442245Z/selected_map50/20261225T232216583743Z/best_map50_epoch034.pt',
     'c8bc0d97e531876cc8713b8c04229eff4d21c31a1fff406b512817511b4d6a14'),
    ('Table3', 'E1', '+ SAME', 300, 28,
     'results/stage2_e1_v1/full/20261225T234312124632Z_84800c95/selected_map50/20261226T031006819618Z/best_map50_epoch028.pt',
     '841ebc90c7028c13f52f6d88e887b21ce1b9f2951c733a34ba75ff0e6d507f47'),
    ('Table3', 'E2', '+ SAME + SSA', 300, 35,
     'results/stage2_e2_v1/full/20261226T033031021745Z_0e98b88f/selected_map50/20261226T064636434618Z/best_map50_epoch035.pt',
     'ce4edbbf19f66e6841b2d20fe2e5b800a732e649a9940fcd8c9700f5c39e4a3b'),
    ('Table3', 'E3', '+ SAME + SSA + SGPLG', 300, 32,
     'results/stage2_e3_v1/full/20261226T073357868974Z_c8a1b34a/selected_map50/20261226T111813537757Z_364cb91e/best_map50_epoch032.pt',
     'c1b493b50502f90334bb470338abec8849e71bec3c323edf31ed46b45ca62acf'),
    ('Table4', 'cnn', 'CNN', 100, 62,
     str(SUITE/'full/cnn/20261226T114025869914Z_ab5230fd/selected_map50/best_map50_epoch062.pt'),
     'ed8bd002ddb96772a1fb8e3aebe0de25218d95ca75f701ed7cd27d73ec04389b'),
    ('Table4', 'resnet50', 'ResNet50', 100, 14,
     str(SUITE/'full/resnet50/20261226T120734904158Z_bb1484e3/selected_map50/best_map50_epoch014.pt'),
     'f24816a3e3526ee2ad752c32533673c1b4c2feee8dc19b8e49dace72afff603f'),
    ('Table4', 'swin_t', 'Swin Transformer', 100, 60,
     str(SUITE/'full/swin_t/20261226T130255743731Z_4a41d857/selected_map50/best_map50_epoch060.pt'),
     '76914b9333e6b7f81f9d915587582b2fbc65d5a4539575b2722a9299f38d0ec0'),
    ('Table4', 'same_random', 'SAME (random)', 100, 63,
     str(SUITE/'full/same_random/20261226T141344148404Z_0a505adc/selected_map50/best_map50_epoch063.pt'),
     'e5a835495dbd7fd826e4a88d3ba18833b7a47fb35b0da95768c88ae05afb2154'),
    ('Table4', 'same_pretrained', 'SAME + SSL', 100, 58,
     str(SUITE/'full/same_pretrained/20261226T144157695289Z_c6a89667/selected_map50/best_map50_epoch058.pt'),
     '760429cdced2e6f723ed53c5bd300a2fad3fcfffeb9e7d9474e1b81228e6ea81'),
]

PROTOCOL = dict(split='test', imgsz=1024, batch=8, device=0, workers=2,
                conf=0.001, iou=0.7, max_det=300, rect=True, augment=False,
                agnostic_nms=False, seed=42, deterministic=True,
                quantize=None, plots=True, save_json=True, save_txt=True,
                save_conf=True, exist_ok=False, verbose=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]


def manifest():
    return [dict(zip(('table', 'id', 'method', 'training_epochs', 'selected_epoch', 'checkpoint', 'sha256'), m)) for m in MODELS]


def runtime():
    import torch, torchvision, ultralytics
    require(torch.cuda.is_available(), 'CUDA required')
    require(torch.__version__ == '2.7.1+cu128', 'Use original torch 2.7.1+cu128 environment')
    require(ultralytics.__version__ == '8.4.257', 'Use original Ultralytics 8.4.257; do not upgrade')
    return dict(torch=torch.__version__, torchvision=torchvision.__version__, ultralytics=ultralytics.__version__,
                gpu=torch.cuda.get_device_name(0), python=sys.version)


def check_checkpoints():
    print('Checking all nine frozen checkpoints before test inference...', flush=True)
    for m in manifest():
        ck = ROOT / m['checkpoint']
        require(ck.is_file() and sha(ck) == m['sha256'], f"Missing or changed checkpoint: {m['id']} {ck}")
        if m['table'] == 'Table4':
            report = read_json(ck.parent.parent/'completion.json')
            for field in ('sha256', 'selected_epoch', 'training_epochs'):
                require(report[field] == m[field], f"Training completion mismatch: {m['id']} {field}")
            require(report['status'] == 'PASSED' and report['test_evaluated'] is False,
                    f"Unexpected completion report: {m['id']}")
        print('PASS', m['id'], 'epoch', m['selected_epoch'], flush=True)


def label_info(path):
    count = 0
    for n, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        vals = line.split()
        require(len(vals) == 5, f'Unexpected label columns: {path}:{n}')
        c, x, y, w, h = map(float, vals)
        require(all(math.isfinite(v) for v in (c,x,y,w,h)) and c == 0 and 0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1, f'Invalid YOLO label: {path}:{n}')
        count += 1
    return count


def check_test_source():
    frozen = read_json(ROOT/SUITE/'reserved_test_image_hashes.json')
    source = ROOT/CANONICAL/'test'/'images'
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    require(len(paths) == 147 and len(set(hashes.values())) == 147 and hashes == frozen,
            'Canonical test files differ from the reserved 147-image manifest')
    return paths, hashes


def prepare():
    import yaml
    from s2shipnet_stage2_e1_v1.scripts.common import verify_inputs
    run = ROOT/RESULTS/stamp()
    run.mkdir(parents=True, exist_ok=False)
    print('INDEPENDENT TEST RUN:', run, flush=True)
    try:
        write_json(run/'runtime.json', runtime())
        shutil.copy2(Path(__file__).resolve(), run/'evaluation_script_snapshot.py')
        write_json(run/'checkpoint_manifest.json', manifest())
        check_checkpoints()
        print('Verifying previously audited train/val/test splits. Please wait...', flush=True)
        _, provenance = verify_inputs(ROOT)
        write_json(run/'original_provenance.json', provenance)
        paths, hashes = check_test_source()
        target = run/'dataset'/'test'
        (target/'images').mkdir(parents=True)
        (target/'labels').mkdir()
        rows = []
        require(len({p.stem for p in paths}) == 147, 'Duplicate test stems')
        for p in paths:
            label = ROOT/CANONICAL/'test'/'labels'/(p.stem+'.txt')
            require(label.is_file(), f'Missing test label: {label}')
            count = label_info(label)
            i_dst, l_dst = target/'images'/p.name, target/'labels'/label.name
            digest, ldigest = hashes[str(p.relative_to(ROOT))], sha(label)
            shutil.copy2(p, i_dst); shutil.copy2(label, l_dst)
            require(sha(i_dst) == digest and sha(l_dst) == ldigest, 'Test copy mismatch')
            rows.append(dict(image=str(i_dst.relative_to(run)), label=str(l_dst.relative_to(run)), original=str(p.relative_to(ROOT)),
                             image_sha256=digest, label_sha256=ldigest, instances=count))
        total = sum(r['instances'] for r in rows)
        require(total > 0, 'No test objects')
        with (run/'test_manifest.csv').open('x', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        # Ultralytics requires train/val keys in dataset YAML; they point to the
        # authoritative non-test directories and are never used for training here.
        data = dict(path=str(run/'dataset'), train=str(ROOT/CANONICAL/'train/images'),
                    val=str(ROOT/CANONICAL/'val/images'), test='test/images', names={0:'ship'}, nc=1)
        with (run/'data.yaml').open('x', encoding='utf-8') as f:
            yaml.safe_dump(data, f, sort_keys=False)
        write_json(run/'protocol.json', dict(status='FROZEN', settings=PROTOCOL, training_performed=False,
                   images=len(rows), instances=total, checkpoint_manifest_sha256=sha(run/'checkpoint_manifest.json'),
                   test_manifest_sha256=sha(run/'test_manifest.csv'), yaml_sha256=sha(run/'data.yaml'),
                   source_sha256=sha(Path(__file__).resolve()), selection='highest validation mAP50; no test selection',
                   precision_recall_definition='Ultralytics DetMetrics default max mean F1 operating point',
                   note='Test metrics may differ from validation metrics. Only copied held-out test data is evaluated.'))
        with (run/'pip_freeze.txt').open('x', encoding='utf-8') as f:
            subprocess.run([sys.executable,'-m','pip','freeze'], stdout=f, check=True)
        print(f'PREPARATION PASSED: {len(rows)} independent test images, {total} ship instances; 9 checkpoint hashes verified.', flush=True)
        print('NEXT: python evaluate_s2shipnet_tables3_4_v1.py evaluate --run',run.relative_to(ROOT), flush=True)
    except BaseException as e:
        write_json(run/'preparation_failure.json',dict(error=repr(e),traceback=traceback.format_exc()))
        raise


def check_run(run):
    require(run.parent == (ROOT/RESULTS).resolve(), 'Wrong evaluation directory')
    p = read_json(run/'protocol.json')
    require(p['status'] == 'FROZEN' and p['settings'] == PROTOCOL and p['source_sha256'] == sha(Path(__file__).resolve()),
            'Evaluation protocol or script differs from preparation')
    require(read_json(run/'runtime.json') == runtime(), 'Runtime changed')
    require(p['checkpoint_manifest_sha256'] == sha(run/'checkpoint_manifest.json') and read_json(run/'checkpoint_manifest.json') == manifest(),
            'Frozen checkpoint manifest changed')
    require(p['test_manifest_sha256'] == sha(run/'test_manifest.csv') and p['yaml_sha256'] == sha(run/'data.yaml'),
            'Test manifest or YAML changed')
    with (run/'test_manifest.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 147 and sum(int(r['instances']) for r in rows) == p['instances'], 'Test counts changed')
    actual = {f.resolve() for f in (run/'dataset/test/images').iterdir() if f.is_file() and f.suffix.lower() in EXTENSIONS}
    require(actual == {(run/r['image']).resolve() for r in rows}, 'Unexpected test images')
    for r in rows:
        require(sha(run/r['image']) == r['image_sha256'] and sha(run/r['label']) == r['label_sha256'], 'Test content changed')
    check_checkpoints()
    return p


def successful_report(run, m, protocol):
    folder=run/m['table']/m['id']
    paths=sorted(folder.glob('*/result.json'))
    require(len(paths)<=1, f"Multiple successful test evaluations for {m['id']}; refuse metric selection")
    if not paths:
        return None
    r=read_json(paths[0])
    require(r['status']=='PASSED' and r['checkpoint_sha256']==m['sha256'] and r['settings']==protocol['settings']
            and r['images']==protocol['images'] and r['protocol_sha256']==sha(run/'protocol.json'), 'Existing result provenance mismatch')
    return r


def evaluate_model(run, m, protocol):
    import torch
    from ultralytics import YOLO
    attempt=run/m['table']/m['id']/stamp()
    attempt.mkdir(parents=True, exist_ok=False)
    ck=ROOT/m['checkpoint']
    print('\nTEST EVALUATION:', m['table'], m['id'], m['method'], 'epoch', m['selected_epoch'], flush=True)
    model=None
    observed={}
    try:
        # Only our own checkpoint, whose SHA256 was verified twice, is loaded.
        model=YOLO(str(ck), task='detect')
        def val_end(validator):
            observed['seen']=int(validator.seen)
            observed['split']=str(validator.args.split)
            observed['dataset_length']=len(validator.dataloader.dataset)
            nt=getattr(validator,'nt_per_class',None)
            if nt is None:
                nt=getattr(validator.metrics,'nt_per_class',None)
            if nt is not None:
                observed['instances']=int(sum(int(x) for x in nt))
        model.add_callback('on_val_end',val_end)
        metrics=model.val(data=str(run/'data.yaml'),project=str(attempt),name='evaluation',**PROTOCOL)
        require(observed.get('seen')==147 and observed.get('dataset_length')==147 and observed.get('split')=='test',
                f'Validator test split/count verification failed: {observed}')
        if 'instances' in observed:
            require(observed['instances']==protocol['instances'],f'Validator instance count differs: {observed}')
        rd=metrics.results_dict
        p,r,ap,ap95=(float(rd[k]) for k in ('metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)'))
        require(all(math.isfinite(v) and 0<=v<=1 for v in (p,r,ap,ap95)), 'Invalid test metrics')
        speed={k:float(v) for k,v in metrics.speed.items()}
        pred=attempt/'evaluation/predictions.json'
        # Ultralytics may omit predictions.json when there are zero detections.
        if not pred.exists():
            require(ap==0,'Predictions JSON absent despite positive AP')
            pred.parent.mkdir(parents=True,exist_ok=True)
            write_json(pred,[])
        report=dict(status='PASSED',table=m['table'],id=m['id'],method=m['method'],training_epochs=m['training_epochs'],
                    selected_epoch=m['selected_epoch'],checkpoint=str(ck),checkpoint_sha256=m['sha256'],
                    protocol_sha256=sha(run/'protocol.json'),split='test',images=147,instances=protocol['instances'],
                    observed=observed,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,map50=ap,map50_95=ap95,
                    speed_ms_per_image=speed,settings=PROTOCOL,predictions=str(pred),predictions_sha256=sha(pred),
                    test_evaluated=True,training_performed=False)
        write_json(attempt/'result.json',report)
        print(json.dumps(report,indent=2),flush=True)
        return report
    except BaseException as e:
        write_json(attempt/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),observed=observed))
        raise
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


def summary(run, reports):
    # New snapshot on each invocation; no existing results are overwritten.
    dest=run/('summary_'+stamp()+'.csv')
    fields=['table','id','method','training_epochs','selected_epoch','precision_pct','recall_pct','f1_pct','map50_pct','map50_95_pct','checkpoint_sha256']
    with dest.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in reports:
            row={k:r[k] for k in fields[:5]+['checkpoint_sha256']}
            row.update({k+'_pct':f'{100*r[k]:.4f}' for k in ('precision','recall','f1','map50','map50_95')})
            writer.writerow(row)
    print('\nINDEPENDENT TEST RESULTS (percent):')
    print('Table | Model | Epoch | P | R | F1 | mAP50 | mAP50:95')
    for r in reports:
        print(f"{r['table']} | {r['id']} | {r['selected_epoch']} | "+' | '.join(f'{100*r[k]:.2f}' for k in ('precision','recall','f1','map50','map50_95')))
    print('SUMMARY:',dest,flush=True)


def evaluate(run):
    protocol=check_run(run)
    reports=[]
    try:
        for m in manifest():
            result=successful_report(run,m,protocol)
            if result is not None:
                print('SKIP already evaluated:',m['id'],flush=True)
            else:
                result=evaluate_model(run,m,protocol)
            reports.append(result)
    finally:
        if reports:
            summary(run,reports)
    require(len(reports)==9,'Incomplete test suite')
    if not (run/'completion.json').exists():
        write_json(run/'completion.json',dict(status='PASSED',models=9,images=147,source_sha256=protocol['source_sha256']))
    print('TABLES 3 AND 4 INDEPENDENT TEST COMPLETE:',run,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','evaluate'))
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.mode=='prepare':
        prepare()
    else:
        require(args.run is not None,'--run is required; use exact prepared run path')
        evaluate((ROOT/args.run).resolve())


if __name__=='__main__':
    main()
