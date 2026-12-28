#!/usr/bin/env python3
"""Table 6: paired 100-epoch S2-ShipNet detector-training synthetic-data ablation.

The same locked Stage-1 encoder and E2 teacher-assisted 190-view SGPLG release
are used in BOTH arms. Only 928 manual synthetic images are added in the second
arm. This tests direct synthetic training data, not synthetic SSL pretraining.
No older dataset, model, result, or source is overwritten.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import math
import shutil
import sys
import traceback
from pathlib import Path
from datetime import datetime, timezone
import uuid

import run_s2shipnet_e3_training_v1 as e3

ROOT=Path.cwd().resolve()
OUT=Path('results/table6_synthetic_ablation_v1')
E3_ROOT=Path('results/stage2_e3_v1/full/20261226T073357868974Z_c8a1b34a')
E3_PILOT=Path('results/stage2_e3_v1/pilot/20261226T070919456135Z_d8ee8600')
E3_SELECTED=E3_ROOT/'selected_map50/20261226T111813537757Z_364cb91e/best_map50_epoch032.pt'
E3_SELECTED_SHA='c1b493b50502f90334bb470338abec8849e71bec3c323edf31ed46b45ca62acf'
TEST_RUN=Path('results/independent_test_tables3_4_v1/20261226T151818025758Z_aecac5ea')
VARIANTS=('real_only','real_plus_synthetic')
COUNTS={'real_only':{'manual_train':676,'synthetic_train':0,'real_train':676,'pseudo_train':190,'train':866,'val':149},
        'real_plus_synthetic':{'manual_train':1604,'synthetic_train':928,'real_train':676,'pseudo_train':190,'train':1794,'val':149}}
FULL_EPOCHS=100
PILOT_EPOCHS=1


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]

sha=e3.sha
js=e3.js
save=e3.save
read_csv=e3.read_csv
write_csv=e3.write_csv


def runtime():
    import torch,torchvision,ultralytics
    require(torch.cuda.is_available() and torch.__version__=='2.7.1+cu128','Verified CUDA/PyTorch environment required')
    require(ultralytics.__version__=='8.4.257','Verified Ultralytics version required')
    return dict(torch=torch.__version__,torchvision=torchvision.__version__,ultralytics=ultralytics.__version__,
                gpu=torch.cuda.get_device_name(0),python=sys.version)


def verify_e3_source():
    from s2shipnet_stage2_e2_v1.scripts.run_e2 import source_hash
    completion=js(ROOT/E3_ROOT/'completion.json')
    require(completion['status']=='PASSED' and completion['epochs']==300,'Original E3 training incomplete')
    require(sha(Path(e3.__file__).resolve())==completion['source_sha256'],'Original E3 script changed')
    require(source_hash()==completion['e2_source_sha256'] and sha(ROOT/e3.E2_PACKAGE/'models/e2.py')==e3.ARCH_SHA,
            'E2 source/architecture changed')
    require(sha(ROOT/E3_SELECTED)==E3_SELECTED_SHA,'Original selected E3 changed')
    require(sha(ROOT/E3_ROOT/'dataset_manifest.csv')==completion['dataset_manifest_sha256'],'Original E3 manifest changed')
    require(sha(ROOT/E3_ROOT/'initial_weights.pt')==e3.INITIAL_SHA,'Original YOLO weights changed')
    require(sha(ROOT/e3.EVALUATION/'approved_pseudo_manifest.csv')==e3.APPROVED_SHA,'Pseudo release changed')
    return completion


def make_overlay(suite,variant,full_rows,real_hashes):
    folder=suite/'data'/variant
    overlay=folder/'dataset'
    for split in ('train','val'):
        (overlay/split/'images').mkdir(parents=True,exist_ok=False)
        (overlay/split/'labels').mkdir(parents=True,exist_ok=False)
    rows=[]
    for r in full_rows:
        r=dict(r)
        if r['split']=='train' and r['supervision']=='manual':
            r['source_type']='real' if r['image_sha256'] in real_hashes else 'synthetic'
            if variant=='real_only' and r['source_type']=='synthetic': continue
        elif r['supervision']=='sgplg':
            require(r['parent_sha256'] in real_hashes,'SGPLG view does not descend from real training parent')
            r['source_type']='pseudo_real_parent'
        else:
            r['source_type']='real'
        src,lab=ROOT/r['source_image'],ROOT/r['source_label']
        dst=overlay/r['split']/'images'/src.name
        dst_lab=overlay/r['split']/'labels'/lab.name
        e3.copy_verified(src,dst,r['image_sha256'])
        e3.copy_verified(lab,dst_lab,r['label_sha256'])
        r['image']=str(dst.relative_to(ROOT));r['label']=str(dst_lab.relative_to(ROOT))
        rows.append(r)
        if len(rows)%200==0: print(variant,'copied',len(rows),'files and annotations',flush=True)
    write_csv(folder/'dataset_manifest.csv',rows)
    return folder,rows


def audit_overlay(folder,variant,rows):
    overlay=folder/'dataset'; counts={k:0 for k in COUNTS[variant]}
    paths={'train':set(),'val':set()}; labels={'train':set(),'val':set()}; hashes=set()
    pseudo_boxes=0
    for r in rows:
        split=r['split']; typ=r['source_type']; p=(ROOT/r['image']).resolve(); l=(ROOT/r['label']).resolve()
        require(split in paths and p.parent==(overlay/split/'images').resolve() and l.parent==(overlay/split/'labels').resolve() and p.stem==l.stem,'Overlay path invalid')
        require(p not in paths[split] and l not in labels[split] and r['image_sha256'] not in hashes,'Duplicate overlay entry')
        require(sha(p)==r['image_sha256'] and sha(l)==r['label_sha256'],'Overlay content changed')
        paths[split].add(p);labels[split].add(l);hashes.add(r['image_sha256']);counts[split]+=1
        if split=='val':
            require(typ=='real' and r['supervision']=='manual','Invalid val supervision')
        elif typ=='pseudo_real_parent':
            require(r['supervision']=='sgplg' and e3.count_labels(l)==int(r['pseudo_boxes'])>0,'Invalid pseudo supervision')
            counts['pseudo_train']+=1;pseudo_boxes+=int(r['pseudo_boxes'])
        else:
            require(typ in ('real','synthetic') and r['supervision']=='manual','Invalid manual supervision')
            counts['manual_train']+=1;counts[typ+'_train']+=1
    require(counts==COUNTS[variant] and pseudo_boxes==2195,f'Wrong {variant} data counts: {counts}, {pseudo_boxes} pseudo boxes')
    for split in paths:
        require({p.resolve() for p in e3.files(overlay/split/'images')}==paths[split],f'Unexpected {split} images')
        require({p.resolve() for p in (overlay/split/'labels').glob('*.txt')}==labels[split],f'Unexpected {split} labels')
    return paths


def pair_check(real_rows,full_rows):
    def canonical(rows):
        return {(r['split'],r['source_image'],r['source_label'],r['image_sha256'],r['label_sha256'],r['source_type'],r['supervision'],r['parent_sha256'],r['pseudo_boxes']) for r in rows}
    require(canonical(real_rows)==canonical([r for r in full_rows if r['source_type']!='synthetic']),
            'Paired configurations differ in more than synthetic images')
    require(len(full_rows)-len(real_rows)==928,'Expected exactly 928 additional synthetic records')


def prepare():
    import yaml
    from s2shipnet_stage2_e1_v1.scripts.common import verify_inputs
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime
    suite=ROOT/OUT/stamp(); suite.mkdir(parents=True,exist_ok=False)
    print('TABLE 6 SUITE:',suite,flush=True)
    try:
        save(suite/'runtime.json',runtime());save_runtime(suite)
        completion=verify_e3_source()
        shutil.copy2(Path(__file__).resolve(),suite/'table6_source_snapshot.py')
        shutil.copy2(Path(e3.__file__).resolve(),suite/'original_e3_source_snapshot.py')
        shutil.copytree(ROOT/e3.E2_PACKAGE,suite/'e2_source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        print('Rechecking original Stage 1, E3 dataset and frozen pseudo-label release...',flush=True)
        records,provenance=verify_inputs(ROOT)
        require(provenance==js(ROOT/E3_ROOT/'base_provenance.json'),'Base provenance differs from original E3')
        require(provenance['initial_yolo_sha256']==e3.INITIAL_SHA,'Wrong initial weights')
        approved,quality=e3.approved_inputs(ROOT,provenance)
        require(len(approved)==190 and sum(int(r['num_pseudo_boxes']) for r in approved)==2195,'Frozen pseudo release mismatch')
        real_hashes={sha(r['path']) for r in records if r['source_type']=='real'}
        syn_hashes={sha(r['path']) for r in records if r['source_type']=='synthetic'}
        require(len(real_hashes)==676 and len(syn_hashes)==928,'Authoritative manifest counts mismatch')
        full_rows=read_csv(ROOT/E3_ROOT/'dataset_manifest.csv')
        e3.audit_dataset(ROOT,ROOT/E3_PILOT/'dataset',full_rows)
        manual_hashes={r['image_sha256'] for r in full_rows if r['split']=='train' and r['supervision']=='manual'}
        require(manual_hashes==real_hashes|syn_hashes,'Original E3 manual data differs from authoritative pool')
        pseudo={(r['image_sha256'],r['label_sha256'],r['parent_sha256']) for r in full_rows if r['supervision']=='sgplg'}
        require(pseudo=={(r['image_sha256'],r['label_sha256'],r['parent_sha256']) for r in approved},'Original E3 pseudo data differs from release')
        save(suite/'base_provenance.json',provenance)
        shutil.copy2(ROOT/E3_ROOT/'dataset_manifest.csv',suite/'original_e3_dataset_manifest.csv')
        shutil.copy2(ROOT/e3.EVALUATION/'approved_pseudo_manifest.csv',suite/'approved_pseudo_manifest.csv')
        shutil.copy2(ROOT/e3.EVALUATION/'evaluation_report.json',suite/'sgplg_evaluation_report.json')
        e3.copy_verified(ROOT/E3_ROOT/'initial_weights.pt',suite/'initial_weights.pt',e3.INITIAL_SHA)
        config=js(ROOT/E3_ROOT/'requested_config.json')
        require(config['epochs']==300 and config['batch']==4 and config['imgsz']==1024 and config['seed']==42 and config['optimizer']=='AdamW' and config['lr0']==.001 and config['save_period']==1 and config['patience']==0 and not config.get('resume',False),'E3 settings differ')
        require(not set(config)&{'model','data','project','name','trainer','cfg','exist_ok'},'Unexpected config path override')
        save(suite/'reference_e3_config.json',config)
        shutil.copy2(ROOT/E3_ROOT/'training/args.yaml',suite/'reference_e3_args.yaml')
        meta={};both={}
        for v in VARIANTS:
            print('Preparing',v,'...',flush=True)
            folder,rows=make_overlay(suite,v,full_rows,real_hashes)
            audit_overlay(folder,v,rows);both[v]=rows
            # Test key intentionally absent: training and selection use val only.
            data=dict(path=str(folder/'dataset'),train='train/images',val='val/images',names={0:'ship'},nc=1)
            with (folder/'data.yaml').open('x',encoding='utf-8') as f: yaml.safe_dump(data,f,sort_keys=False)
            meta[v]=dict(counts=COUNTS[v],pseudo_boxes=2195,manifest_sha256=sha(folder/'dataset_manifest.csv'),yaml_sha256=sha(folder/'data.yaml'))
        pair_check(both[VARIANTS[0]],both[VARIANTS[1]])
        save(suite/'protocol.json',dict(status='FROZEN',source_sha256=sha(Path(__file__).resolve()),
             original_e3_source_sha256=completion['source_sha256'],e2_source_sha256=completion['e2_source_sha256'],
             config_sha256=sha(suite/'reference_e3_config.json'),args_sha256=sha(suite/'reference_e3_args.yaml'),
             initial_yolo_sha256=e3.INITIAL_SHA,approved_manifest_sha256=e3.APPROVED_SHA,variants=meta,
             full_epochs=FULL_EPOCHS,pilot_epochs=PILOT_EPOCHS,selection='highest validation mAP50',
             interpretation='Only supervised synthetic images differ. Both use identical pretrained encoder and same fixed real-parent SGPLG views from an E2 teacher trained with synthetic data.',test_used_for_training=False))
        print('TABLE 6 PREPARATION PASSED: matched real data, pseudo data and validation. Only 928 synthetic inputs differ.',flush=True)
        print('NEXT: python run_s2shipnet_table6_v1.py pilot --suite',suite.relative_to(ROOT),flush=True)
    except BaseException as exc:
        save(suite/'preparation_failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise


def check_suite(suite):
    require(suite.parent==(ROOT/OUT).resolve(),'Invalid suite path')
    p=js(suite/'protocol.json');c=verify_e3_source()
    require(p['status']=='FROZEN' and p['source_sha256']==sha(Path(__file__).resolve()),'Table 6 source changed')
    require(p['original_e3_source_sha256']==c['source_sha256'] and p['e2_source_sha256']==c['e2_source_sha256'],'Original source changed')
    require(js(suite/'runtime.json')==runtime(),'Runtime changed')
    require(sha(suite/'initial_weights.pt')==e3.INITIAL_SHA and sha(suite/'reference_e3_config.json')==p['config_sha256'] and sha(suite/'reference_e3_args.yaml')==p['args_sha256'],'Initial weights/config changed')
    require(sha(suite/'approved_pseudo_manifest.csv')==e3.APPROVED_SHA,'Pseudo manifest changed')
    rows={}
    print('Rechecking both data overlays. Please wait...',flush=True)
    for v in VARIANTS:
        folder=suite/'data'/v; meta=p['variants'][v]
        require(sha(folder/'dataset_manifest.csv')==meta['manifest_sha256'] and sha(folder/'data.yaml')==meta['yaml_sha256'],'Data manifest or YAML changed')
        rows[v]=read_csv(folder/'dataset_manifest.csv');audit_overlay(folder,v,rows[v])
    pair_check(rows[VARIANTS[0]],rows[VARIANTS[1]])
    print('TABLE 6 PAIRED DATA VERIFICATION PASSED',flush=True)
    return p,rows


def completed(suite,kind,variant):
    reports=sorted((suite/kind/variant).glob('*/completion.json'))
    require(len(reports)<=1,f'Multiple successful runs for {variant}; refuse ambiguous selection')
    if not reports: return None
    r=js(reports[0]);require(r['status']=='PASSED' and r['source_sha256']==sha(Path(__file__).resolve()) and r['protocol_sha256']==sha(suite/'protocol.json'),'Completion provenance mismatch')
    require(r['training_epochs']==(FULL_EPOCHS if kind=='full' else PILOT_EPOCHS),'Completion epochs differ')
    require(sha(ROOT/r['checkpoint'])==r['sha256'],'Selected checkpoint changed')
    return r


def train(suite,kind,variant,rows):
    import torch
    from ultralytics import YOLO
    from s2shipnet_stage2_e1_v1.scripts.common import load_encoder_export
    from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    from s2shipnet_stage2_e2_v1.scripts.trainer import E2Trainer
    from s2shipnet_stage2_e2_v1.scripts.run_e2 import PROTOCOL_KEYS, differences, yaml_read
    prior=completed(suite,kind,variant)
    if prior:
        print('SKIP completed',kind,variant,flush=True);return prior
    if kind=='full': require(completed(suite,'pilot',variant) is not None,f'Run pilot first: {variant}')
    epochs=FULL_EPOCHS if kind=='full' else PILOT_EPOCHS
    run=suite/kind/variant/stamp();run.mkdir(parents=True,exist_ok=False)
    print('TABLE 6',kind.upper(),variant,run,flush=True)
    mdl=None
    try:
        folder=suite/'data'/variant
        expected_paths=audit_overlay(folder,variant,rows)
        config=js(suite/'reference_e3_config.json');config['epochs']=epochs
        expected=yaml_read(suite/'reference_e3_args.yaml');expected['epochs']=epochs
        save(run/'requested_config.json',config)
        shutil.copy2(folder/'data.yaml',run/'data.yaml')
        shutil.copy2(folder/'dataset_manifest.csv',run/'dataset_manifest.csv')
        e3.copy_verified(suite/'initial_weights.pt',run/'initial_weights.pt',e3.INITIAL_SHA)
        mdl=YOLO(str(run/'initial_weights.pt'))
        def check_optimizer(trainer):
            m=trainer.model
            require(type(m) is E2DetectionModel,'Wrong detector architecture')
            assert_encoder_exact(m,load_encoder_export(ROOT))
            require(sum(p.numel() for p in m.parameters())==4918204 and m.e2_matched_yolo_tensors==685,'E2 architecture or weight transfer changed')
            ids={id(p) for group in trainer.optimizer.param_groups for p in group['params']}
            groups={}
            for prefix in ('same_encoder.','same_fusions.','ssa_blocks.'):
                branch=[p for n,p in m.named_parameters() if n.startswith(prefix)]
                require(branch and all(p.requires_grad and id(p) in ids for p in branch),f'Branch not trainable: {prefix}')
                groups[prefix]=sum(p.numel() for p in branch)
            mixes=[b.mix_logit.sigmoid().detach().item() for b in m.ssa_blocks]
            require(len(mixes)==3 and all(abs(x-.02)<1e-5 for x in mixes),'SSA gates not fresh')
            ds=trainer.train_loader.dataset
            require(len(ds.im_files)==COUNTS[variant]['train'] and {Path(p).resolve() for p in ds.im_files}==expected_paths['train'],'Wrong actual training images')
            loaded={str(Path(r['im_file']).resolve()):len(r['cls']) for r in ds.labels}
            pseudo={str((ROOT/r['image']).resolve()):int(r['pseudo_boxes']) for r in rows if r['supervision']=='sgplg'}
            require(len(pseudo)==190 and sum(pseudo.values())==2195 and all(loaded.get(k)==v for k,v in pseudo.items()),'Wrong pseudo-labels loaded')
            vl=getattr(trainer,'test_loader',None)
            if vl is not None: require({Path(p).resolve() for p in vl.dataset.im_files}==expected_paths['val'],'Wrong validation images')
            h=hashlib.sha256()
            for name,tensor in sorted(m.state_dict().items()):
                t=tensor.detach().cpu().contiguous();h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            initial=h.hexdigest()
            # Compare fresh initialization across all successful pilots and full runs.
            for report in suite.glob('*/*/*/optimizer_verification.json'):
                if (report.parent/'completion.json').is_file(): require(js(report)['initial_model_sha256']==initial,'Model starting state differs across arms')
            save(run/'optimizer_verification.json',dict(status='PASSED',initial_model_sha256=initial,counts=COUNTS[variant],
                pseudo_boxes=2195,initial_ssa_mix=mixes,branch_parameters=groups,same_encoder_exact=True))
            print('EXACT INITIALIZATION, OPTIMIZER AND TRAIN DATA: PASSED',flush=True)
        mdl.add_callback('on_train_start',check_optimizer)
        mdl.train(trainer=E2Trainer,data=str(run/'data.yaml'),project=str(run),name='training',exist_ok=False,**config)
        training=run/'training';actual=yaml_read(training/'args.yaml')
        diff=differences(expected,actual,PROTOCOL_KEYS)
        save(run/'protocol_comparison.json',dict(status='PASSED' if not diff else 'DIFFERENT',differences=diff,
             planned_difference='100 (full) or 1 (pilot) epochs; differing count of manual synthetic training images only'))
        require(not diff,f'Resolved protocol differs: {diff}')
        require(js(run/'optimizer_verification.json')['status']=='PASSED','Optimizer verification missing')
        audit_overlay(folder,variant,rows)
        metrics=read_csv(training/'results.csv');require(len(metrics)==epochs and [int(float(r['epoch'])) for r in metrics]==list(range(1,epochs+1)),'Training incomplete')
        require(all((training/'weights'/f'epoch{i}.pt').is_file() for i in range(epochs)),'Missing periodic checkpoints')
        require(all(math.isfinite(float(r['metrics/mAP50(B)'])) for r in metrics),'Nonfinite validation metrics')
        best=max(metrics,key=lambda r:float(r['metrics/mAP50(B)']));ep=int(float(best['epoch']))
        orig=training/'weights'/f'epoch{ep-1}.pt'
        ck=torch.load(orig,map_location='cpu',weights_only=False)
        selected=ck.get('ema');selected=selected if selected is not None else ck.get('model')
        require(ck['epoch']==ep-1 and type(selected) is E2DetectionModel,'Checkpoint epoch/model mismatch')
        del ck,selected
        dest=run/'selected_map50'/stamp();dest.mkdir(parents=True,exist_ok=False)
        checkpoint=dest/f'best_map50_epoch{ep:03d}.pt'; digest=sha(orig);e3.copy_verified(orig,checkpoint,digest)
        p,r=float(best['metrics/precision(B)']),float(best['metrics/recall(B)'])
        result=dict(status='PASSED',variant=variant,training_epochs=epochs,selected_epoch=ep,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,
            map50=float(best['metrics/mAP50(B)']),map50_95=float(best['metrics/mAP50-95(B)']),counts=COUNTS[variant],pseudo_boxes=2195,
            checkpoint=str(checkpoint.relative_to(ROOT)),sha256=digest,source_sha256=sha(Path(__file__).resolve()),protocol_sha256=sha(suite/'protocol.json'),test_evaluated=False)
        save(dest/'selection_report.json',result);save(run/'completion.json',result)
        print(json.dumps(result,indent=2),flush=True);return result
    except BaseException as exc:
        save(run/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
    finally:
        if mdl is not None: del mdl
        gc.collect();torch.cuda.empty_cache()


def train_pair(suite,kind,variant):
    _,rows=check_suite(suite)
    chosen=VARIANTS if variant=='all' else (variant,)
    for v in chosen: train(suite,kind,v,rows[v])
    if all(completed(suite,kind,v) is not None for v in VARIANTS):
        reports=[completed(suite,kind,v) for v in VARIANTS]
        print('TABLE 6',kind.upper(),'BOTH COMPLETED (validation)',flush=True)
        for r in reports: print(r['variant'],r['selected_epoch'],*[f'{100*r[k]:.2f}' for k in ('precision','recall','f1','map50','map50_95')],flush=True)
        if kind=='pilot': print('NEXT: python run_s2shipnet_table6_v1.py full --suite',suite.relative_to(ROOT),flush=True)
        else: print('NEXT: python run_s2shipnet_table6_v1.py test --suite',suite.relative_to(ROOT),flush=True)


def test(suite):
    # Reuse the exact already-verified Tables 3/4 evaluator and frozen test data.
    import yaml
    import evaluate_s2shipnet_tables3_4_v1 as ev
    check_suite(suite)
    reports=[completed(suite,'full',v) for v in VARIANTS]
    require(all(r is not None for r in reports),'Both full runs must complete before test evaluation')
    old=ROOT/TEST_RUN; proto=ev.check_run(old)
    require(js(old/'completion.json')['status']=='PASSED' and proto['images']==147 and proto['instances']==1175,'Original frozen test evaluation unavailable')
    models=[dict(table='Table6',id=r['variant'],method='Real SAR + fixed pseudo views' if r['variant']=='real_only' else 'Real + synthetic SAR + fixed pseudo views',
                 training_epochs=r['training_epochs'],selected_epoch=r['selected_epoch'],checkpoint=r['checkpoint'],sha256=r['sha256']) for r in reports]
    base=suite/'test_evaluation';base.mkdir(exist_ok=True)
    existing=sorted(base.glob('*/protocol.json'))
    require(len(existing)<=1,'Ambiguous test evaluation runs')
    if existing:
        run=existing[0].parent;p=js(existing[0]);require(p['settings']==ev.PROTOCOL and js(run/'checkpoint_manifest.json')==models,'Frozen test protocol/models changed')
    else:
        run=base/stamp();run.mkdir(exist_ok=False)
        shutil.copytree(old/'dataset/test',run/'dataset/test',ignore=shutil.ignore_patterns('*.cache'))
        shutil.copy2(old/'test_manifest.csv',run/'test_manifest.csv')
        shutil.copy2(Path(ev.__file__).resolve(),run/'evaluation_source_snapshot.py')
        save(run/'checkpoint_manifest.json',models)
        data=dict(path=str(run/'dataset'),train=str(ROOT/e3.DATASET/'train/images'),val=str(ROOT/e3.DATASET/'val/images'),test='test/images',names={0:'ship'},nc=1)
        with (run/'data.yaml').open('x',encoding='utf-8') as f: yaml.safe_dump(data,f,sort_keys=False)
        p=dict(status='FROZEN',settings=ev.PROTOCOL,images=147,instances=1175,original_test_protocol_sha256=sha(old/'protocol.json'),
               test_manifest_sha256=sha(run/'test_manifest.csv'),yaml_sha256=sha(run/'data.yaml'),checkpoint_manifest_sha256=sha(run/'checkpoint_manifest.json'),selection='highest validation mAP50',training_performed=False)
        save(run/'protocol.json',p)
    require(sha(run/'test_manifest.csv')==p['test_manifest_sha256']==sha(old/'test_manifest.csv') and sha(run/'data.yaml')==p['yaml_sha256'] and sha(run/'checkpoint_manifest.json')==p['checkpoint_manifest_sha256'],'Frozen test files changed')
    test_rows=read_csv(run/'test_manifest.csv');require(len(test_rows)==147,'Wrong test count')
    require({q.resolve() for q in e3.files(run/'dataset/test/images')}=={(run/r['image']).resolve() for r in test_rows},'Unexpected test images')
    for r in test_rows: require(sha(run/r['image'])==r['image_sha256'] and sha(run/r['label'])==r['label_sha256'],'Test copied data changed')
    print('TABLE 6 HELD-OUT TEST RUN:',run,flush=True)
    results=[]
    try:
        for m in models:
            r=ev.successful_report(run,m,p)
            if r is None:r=ev.evaluate_model(run,m,p)
            else:print('SKIP tested',m['id'],flush=True)
            results.append(r)
    finally:
        if results:ev.summary(run,results)
    require(len(results)==2,'Incomplete test results')
    if not (run/'completion.json').exists():save(run/'completion.json',dict(status='PASSED',models=2,images=147))
    print('TABLE 6 INDEPENDENT TEST COMPLETED:',run,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','pilot','full','test'))
    p.add_argument('--suite',type=Path);p.add_argument('--variant',choices=VARIANTS+('all',),default='all');a=p.parse_args()
    if a.mode=='prepare':return prepare()
    require(a.suite is not None,'--suite required');suite=(ROOT/a.suite).resolve()
    if a.mode=='test':return test(suite)
    train_pair(suite,a.mode,a.variant)

if __name__=='__main__':main()
