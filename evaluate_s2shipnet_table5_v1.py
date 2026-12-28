#!/usr/bin/env python3
"""Independent Table 5 test evaluation: six preselected, frozen checkpoints.
Run from S2-ShipNet-Code in the existing WSL venv. No training or test selection.
Reuses the previously audited SSTD test split and evaluation settings.
"""
from __future__ import annotations
import argparse, fcntl, math, shutil, traceback
from collections import Counter
from pathlib import Path
import run_s2shipnet_table5_v1 as ssl
import run_s2shipnet_table2_v1 as t
import evaluate_s2shipnet_tables3_4_v1 as prior

ROOT=ssl.ROOT
SCRIPT=Path(__file__).resolve()
CAMPAIGN=ROOT/'results/table5_ssl_v1/20261227T184901624023Z_d36b76e2'
SUMMARY=CAMPAIGN/'validation_summary_20261227T220329326600Z_7603b141.json'
OLD_TEST=ROOT/'results/independent_test_tables3_4_v1/20261226T151818025758Z_aecac5ea'
OUT=ROOT/'results/independent_test_table5_v1'
TRAIN_PROTOCOL_SHA='87989cab0f5999576620fdeb74db2137ca4cc4723d9134e4fb4720bbc1110975'
SCATTERING_SHA='e2e174f0b9d04b05c72cec4b406a57bfe6cb5f69717b034f257f186c50cc9d52'
EPOCHS=dict(zip(ssl.ORDER,(7,12,16,28,13,28)))
SETTINGS=dict(prior.PROTOCOL)
METRICS=('precision','recall','f1','map50','map50_95')
require=ssl.require
sha=ssl.sha
js=ssl.js
save=ssl.save
rows=ssl.rows


def audit_training():
    require(ssl.ORDER==('yolov12n','same_random','mae','simmim','simclr','scattering'),'Unexpected methods')
    require(sha(CAMPAIGN/'protocol.json')==TRAIN_PROTOCOL_SHA,'Training protocol differs from completed run')
    cfg=ssl.protocol()
    parent=ssl.audit_parent()
    rr=ssl.audit_campaign(CAMPAIGN,cfg)
    require(rr==parent and Counter(r['split'] for r in rr)=={'train':676,'val':149},'Training manifest changed')
    require(cfg['synthetic_images']==0 and cfg['pseudo_images']==0 and not cfg['ssa'] and not cfg['sgplg'] and cfg['ssl_epochs']==100,'Not the real-only SSL protocol')
    summary=js(SUMMARY)
    require(summary['status']=='PASSED' and summary['failed']=={} and summary['test_evaluated'] is False,'Training summary incomplete')
    require([r['method_id'] for r in summary['completed']]==list(ssl.ORDER),'Unexpected completed method order')
    result=[]
    for s in summary['completed']:
        method=s['method_id'];r=ssl.detector_done(CAMPAIGN,method)
        require(r is not None and r==s and r['test_evaluated'] is False,'Detector provenance differs: '+method)
        ck=(ROOT/r['checkpoint']).resolve()
        require(ck.is_relative_to(CAMPAIGN/'detectors'/method) and ck.name==f"best_map50_epoch{EPOCHS[method]:03d}.pt",'Wrong selected weight: '+method)
        require(r['selected_epoch']==EPOCHS[method] and r['planned_epochs']==100 and r['backend']=='ultralytics','Unexpected training budget/selection')
        history=rows(ck.parent.parent/'training/results.csv')
        actual=len(history)
        require(actual==r['training_epochs'] and [int(float(x['epoch'])) for x in history]==list(range(1,actual+1)),'Epoch history differs: '+method)
        best=max(history,key=lambda x:float(x['metrics/mAP50(B)']))
        require(int(float(best['epoch']))==r['selected_epoch'],'Checkpoint not selected by validation AP50')
        metrics=t.metric_row(best)
        require(all(math.isclose(metrics[k],r[k],rel_tol=1e-9,abs_tol=1e-10) for k in METRICS),'Training metrics differ')
        require(sha(ck)==r['sha256'],'Checkpoint hash mismatch')
        if method=='scattering':require(r['sha256']==SCATTERING_SHA,'Scattering checkpoint differs from supplied completion log')
        if method=='yolov12n':require(r['encoder_sha256'] is None and r['ssl_epochs']==0,'Native control mismatch')
        else:
            export=ssl.export_record(CAMPAIGN,method)
            require(export is not None and export['encoder_sha256']==r['encoder_sha256'] and export['epochs']==r['ssl_epochs'],'Encoder provenance differs')
        result.append(dict(table='Table5',id=method,method=r['method'],training_epochs=actual,
                           selected_epoch=r['selected_epoch'],checkpoint=r['checkpoint'],sha256=r['sha256'],
                           ssl_epochs=r['ssl_epochs'],encoder_sha256=r['encoder_sha256'],
                           completion_sha256=sha(ck.parent.parent/'completion.json')))
        print('PASS',method,'epoch',r['selected_epoch'],'SHA256',r['sha256'],flush=True)
    return result,rr


def audit_source():
    p=prior.check_run(OLD_TEST)
    require(p['settings']==SETTINGS and p['images']==147 and p['instances']==1175,'Earlier test protocol differs')
    rr=rows(OLD_TEST/'test_manifest.csv')
    _,reserved=prior.check_test_source()
    require({x['original']:x['image_sha256'] for x in rr}==reserved,'Reserved test source differs')
    for x in rr:
        require(sha(ROOT/prior.CANONICAL/'test/labels'/Path(x['label']).name)==x['label_sha256'],'Canonical test annotation differs')
    return rr


def prepare():
    import yaml
    run=OUT/ssl.stamp();run.mkdir(parents=True,exist_ok=False)
    print('TABLE 5 INDEPENDENT TEST RUN:',run,flush=True)
    try:
        models,dev=audit_training();test=audit_source()
        require(not {x['image_sha256'] for x in dev}&{x['image_sha256'] for x in test},'Train/validation and test overlap')
        save(run/'checkpoint_manifest.json',models)
        save(run/'runtime.json',prior.runtime())
        shutil.copy2(SCRIPT,run/'evaluation_script_snapshot.py')
        for x in test:
            for k in ('image','label'):
                dest=run/x[k];dest.parent.mkdir(parents=True,exist_ok=True)
                ssl.copy_checked(OLD_TEST/x[k],dest,x[k+'_sha256'])
        ssl.csvout(run/'test_manifest.csv',test)
        data=dict(path=str(run/'dataset'),train=str(CAMPAIGN/'dataset/train/images'),val=str(CAMPAIGN/'dataset/val/images'),test='test/images',nc=1,names={0:'ship'})
        with (run/'data.yaml').open('x',encoding='utf-8') as f:yaml.safe_dump(data,f,sort_keys=False)
        save(run/'protocol.json',dict(status='FROZEN',settings=SETTINGS,images=147,instances=1175,
              training_performed=False,selection='highest validation mAP50; first tie; no test selection',
              train_protocol_sha256=TRAIN_PROTOCOL_SHA,validation_summary_sha256=sha(SUMMARY),
              source_test_protocol_sha256=sha(OLD_TEST/'protocol.json'),source_sha256=sha(SCRIPT),
              test_manifest_sha256=sha(run/'test_manifest.csv'),yaml_sha256=sha(run/'data.yaml'),
              checkpoint_manifest_sha256=sha(run/'checkpoint_manifest.json'),
              precision_recall_definition='same Ultralytics DetMetrics max mean F1 operating point as Tables 3 and 4'))
        print('PREPARATION PASSED: six frozen checkpoints; 147 test images, 1175 ships.',flush=True)
        print('NEXT: python -u evaluate_s2shipnet_table5_v1.py evaluate --run',run.relative_to(ROOT),flush=True)
        return run
    except BaseException as e:
        save(run/'preparation_failure.json',dict(error=repr(e),traceback=traceback.format_exc()));raise


def check(run):
    require(run.parent==OUT.resolve(),'Wrong evaluation directory')
    p=js(run/'protocol.json')
    require(p['status']=='FROZEN' and p['settings']==SETTINGS and p['images']==147 and p['instances']==1175,'Protocol changed')
    require(p['source_sha256']==sha(SCRIPT) and p['train_protocol_sha256']==sha(CAMPAIGN/'protocol.json') and p['validation_summary_sha256']==sha(SUMMARY) and p['source_test_protocol_sha256']==sha(OLD_TEST/'protocol.json'),'Source changed')
    require(js(run/'runtime.json')==prior.runtime(),'Runtime changed')
    for key,path in [('test_manifest_sha256','test_manifest.csv'),('checkpoint_manifest_sha256','checkpoint_manifest.json'),('yaml_sha256','data.yaml')]:
        require(p[key]==sha(run/path),'Frozen file changed: '+path)
    manifest=js(run/'checkpoint_manifest.json');source=js(SUMMARY)['completed']
    require(len(manifest)==len(source)==6 and [m['id'] for m in manifest]==list(ssl.ORDER),'Incomplete manifest')
    for m,r in zip(manifest,source):
        ck=ROOT/m['checkpoint']
        require(m['id']==r['method_id'] and m['selected_epoch']==r['selected_epoch']==EPOCHS[m['id']] and m['checkpoint']==r['checkpoint'] and m['sha256']==r['sha256']==sha(ck) and m['completion_sha256']==sha(ck.parent.parent/'completion.json'),'Frozen checkpoint changed')
    rr=rows(run/'test_manifest.csv')
    require(rr==rows(OLD_TEST/'test_manifest.csv') and len(rr)==147 and sum(int(x['instances']) for x in rr)==1175,'Test manifest changed')
    for kind,directory in [('image','images'),('label','labels')]:
        expected={(run/x[kind]).resolve() for x in rr}
        actual={f.resolve() for f in (run/'dataset/test'/directory).iterdir() if f.is_file()}
        require(expected==actual,'Unexpected test files')
        for x in rr:require(sha(run/x[kind])==x[kind+'_sha256'],'Test bytes changed')
    return p,manifest


def evaluate(run):
    p,manifest=check(run);reports=[];failures={}
    for m in manifest:
        try:
            r=prior.successful_report(run,m,p)
            if r is not None:
                require(sha(r['predictions'])==r['predictions_sha256'],'Previous predictions changed')
                print('SKIP already evaluated',m['id'],flush=True)
            else:r=prior.evaluate_model(run,m,p)
            reports.append(r)
        except Exception as e:
            failures[m['id']]=repr(e);print('FAILED (preserved):',m['id'],repr(e),flush=True)
    if reports:prior.summary(run,reports)
    print('TABLE 5 TEST RESULTS (percent)\nMethod | Epoch | P | R | F1 | mAP50 | mAP50:95',flush=True)
    for r in reports:print(r['id'],r['selected_epoch'],*[f'{100*r[k]:.2f}' for k in METRICS],flush=True)
    if failures:save(run/('failure_summary_'+ssl.stamp()+'.json'),failures)
    require(len(reports)==6 and not failures,'Incomplete test suite: '+str(failures))
    if not (run/'completion.json').exists():save(run/'completion.json',dict(status='PASSED',models=6,images=147,instances=1175,protocol_sha256=sha(run/'protocol.json'),training_performed=False,test_evaluated=True))
    print('TABLE 5 INDEPENDENT TEST COMPLETE:',run,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('all','prepare','evaluate'),nargs='?',default='all')
    parser.add_argument('--run',type=Path)
    a=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode in ('all','prepare'):
            run=prepare()
            if a.mode=='all':evaluate(run)
        else:
            require(a.run is not None,'--run required');evaluate((ROOT/a.run).resolve())

if __name__=='__main__':main()
