#!/usr/bin/env python3
"""Evaluate frozen SSTD Table 2 checkpoints; no training or test selection.
Reuses the exact independent-test E0/E3 results from Tables 3/4. Saves raw
and standardized original-image-coordinate predictions for Tables 8 and 9.
Run from the existing S2-ShipNet-Code project, in its original WSL venv.
"""
from __future__ import annotations
import argparse, gc, json, math, shutil, traceback, time
from pathlib import Path
from types import SimpleNamespace
import run_s2shipnet_table2_v1 as t
import evaluate_s2shipnet_tables3_4_v1 as prior

ROOT=t.ROOT
SCRIPT=Path(__file__).resolve()
SUITE=ROOT/"results/table2_comparison_v1/20261226T220047163471Z_ab954ed2"
PREVIOUS=ROOT/"results/independent_test_tables3_4_v1/20261226T151818025758Z_aecac5ea"
RECOVERY=SUITE/"recovery_v2/20261227T051306244234Z_fef2dcc6/recovery_summary.json"
OUT=ROOT/"results/independent_test_table2_v1"
KEYS=("precision","recall","f1","map50","map50_95")
ORDER=("faster_rcnn","retinanet","detr","yolov8n","yolov11n","yolov12n","rtdetr_l","msfa","sar_nano","s2shipnet")
EXPECTED={"faster_rcnn":(38,6),"retinanet":(48,41),"detr":(69,54),"yolov8n":(21,6),
          "yolov11n":(100,21),"yolov12n":(300,34),"rtdetr_l":(42,27),
          "msfa":(37,22),"sar_nano":(21,6),"s2shipnet":(300,32)}
NEW={
 "detr":("detr_stable_retry_v2/20261227T051723381303Z_c92c595a","5f903c9f5d17198d0a0e6601a29d913b0563c71c36ed5f0fe6b9c71c84cb2be2"),
 "msfa":("msfa_reimplementation_v2/full/20261227T092123030331Z_fbe4f837","06644023fedb4402ed6b1d5ef451956affcf89825090748192c321e28024b666"),
 "sar_nano":("sar_nano_reimplementation_v1/full/20261227T084848725058Z_01a22666","25120729049ff3cfe0fed89cea642c6792911b4acb54b7f2a0e9c2b37093a207")}
PROTOCOL=dict(prior.PROTOCOL)
def require(ok,msg):t.require(ok,msg)
def digest(path):return t.sha(path)
def met(r):
    out={k:float(r[k]) for k in KEYS}
    require(all(math.isfinite(v) and 0<=v<=1 for v in out.values()),"Invalid metrics")
    return out
def manifest():
    old=t.js(RECOVERY)
    require(old["test_evaluation_performed"] is False,"Recovery provenance")
    require(old["reused"]==t.FROZEN,"Changed reused model records")
    records={r["model"]:r for r in old["models"]}
    require(set(records)=={"yolov11n","faster_rcnn","yolov8n","rtdetr_l","retinanet"},"Recovery models mismatch")
    for name,(path,d) in NEW.items():
        r=t.js(SUITE/path/"completion.json")
        require(r["status"]=="PASSED" and r["sha256"]==d,"New training report mismatch: "+name)
        require(met(r)["map50"]>0,"Invalid completed model")
        records[name]=r
    records.update(t.FROZEN)
    out=[]
    for name in ORDER:
        r=records[name]
        actual,ep=EXPECTED[name]
        require(r["training_epochs"]==actual and r["selected_epoch"]==ep,"Unexpected epoch: "+name)
        ck=ROOT/r["checkpoint"]
        require(ck.is_file() and digest(ck)==r["sha256"],"Checkpoint hash failed: "+name)
        if name not in t.FROZEN:
            require(r["test_evaluated"] is False,"Training report indicates test use")
            met(r)
        m={"id":name,"method":r["method"],"training_epochs":actual,"selected_epoch":ep,
           "checkpoint":r["checkpoint"],"sha256":r["sha256"],
           "training_status":r.get("training_status",r.get("status","REUSED_300_EPOCHS")),
           "backend":r.get("backend","ultralytics"),"validation":{k:r[k] for k in KEYS} if all(k in r for k in KEYS) else None}
        if name in ("msfa","sar_nano"):
            source=ROOT/("run_s2shipnet_msfa_reimpl_v2.py" if name=="msfa" else "run_s2shipnet_sar_nano_reimpl_v1.py")
            require(digest(source)==r["source_sha256"],"Model source changed: "+name)
            m["source_sha256"]=r["source_sha256"]
            m["assumptions"]=r["assumptions"]
        out.append(m)
        print("PASS",name,"epoch",ep,flush=True)
    return out

def ensure_test_manifest(run):
    rs=t.rows(run/"test_manifest.csv")
    require(len(rs)==147 and sum(int(r["instances"]) for r in rs)==1175,"Wrong test counts")
    require(set(t.images(run/"dataset/test/images"))=={run/r["image"] for r in rs},"Unexpected test images")
    require(set((run/"dataset/test/labels").glob("*.txt"))=={run/r["label"] for r in rs},"Unexpected test labels")
    for r in rs:
        require(digest(run/r["image"])==r["image_sha256"] and digest(run/r["label"])==r["label_sha256"],"Test bytes changed")
    return rs

def prepare():
    import yaml
    t.verify(SUITE)
    prior.check_run(PREVIOUS)
    models=manifest()
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    print("TABLE 2 TEST RUN:",run,flush=True)
    try:
        shutil.copy2(SCRIPT,run/"evaluation_script_snapshot.py")
        t.save(run/"runtime.json",t.verify_runtime())
        for split in ("images","labels"):(run/"dataset/test"/split).mkdir(parents=True)
        rs=t.rows(PREVIOUS/"test_manifest.csv")
        holdout={r["image_sha256"] for r in rs}
        training={r["image_sha256"] for r in t.rows(SUITE/"dataset_manifest.csv")}
        require(not holdout&training,"Test/train-val hash overlap")
        for r in rs:
            require(digest(ROOT/r["original"])==r["image_sha256"],"Original test image differs")
            origlabel=t.CANON/"test/labels"/Path(r["label"]).name
            require(digest(origlabel)==r["label_sha256"],"Original test label differs")
            t.copy(PREVIOUS/r["image"],run/r["image"],r["image_sha256"])
            t.copy(PREVIOUS/r["label"],run/r["label"],r["label_sha256"])
        t.csvout(run/"test_manifest.csv",rs)
        ensure_test_manifest(run)
        shutil.copy2(SUITE/"reference_config.json",run/"reference_config.json")
        with (run/"data.yaml").open("x") as f:
            yaml.safe_dump({"path":str(run/"dataset"),"train":str(SUITE/"dataset/train/images"),
                            "val":str(SUITE/"dataset/val/images"),"test":"test/images","nc":1,"names":{0:"ship"}},f,sort_keys=False)
        t.save(run/"checkpoint_manifest.json",models)
        t.save(run/"protocol.json",{"status":"FROZEN","source_sha256":digest(SCRIPT),"images":147,"instances":1175,
          "settings":PROTOCOL,"selection":"fixed validation mAP50 checkpoints; no test selection",
          "previous_test_run":str(PREVIOUS.relative_to(ROOT)),"previous_test_manifest_sha256":digest(PREVIOUS/"test_manifest.csv"),
          "checkpoint_manifest_sha256":digest(run/"checkpoint_manifest.json"),
          "test_manifest_sha256":digest(run/"test_manifest.csv"),"yaml_sha256":digest(run/"data.yaml"),
          "reference_config_sha256":digest(run/"reference_config.json"),
          "note":"YOLO uses prior rectangular validation protocol; native RT-DETR uses square inputs, no NMS. Torchvision/HF models use square 1024 inputs and original native inference with common confidence floor 0.001, max_det 300, IoU matching and Ultralytics AP. E0/E3 results reused exactly. P/R at Ultralytics max mean F1 operating point. No retraining."})
        print("PREPARATION PASSED: 10 checkpoints, 147 test images, 1175 boxes.",flush=True)
        print("NEXT: python -u evaluate_s2shipnet_table2_v1.py evaluate --run",run.relative_to(ROOT),flush=True)
        return run
    except BaseException as exc:
        t.save(run/"preparation_failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise

def check(run):
    require(run.parent==OUT.resolve(),"Incorrect evaluation run")
    p=t.js(run/"protocol.json")
    require(p["status"]=="FROZEN" and p["source_sha256"]==digest(SCRIPT) and p["settings"]==PROTOCOL,"Protocol or script changed")
    require(t.js(run/"runtime.json")==t.verify_runtime(),"Runtime changed")
    for name,key in (("checkpoint_manifest.json","checkpoint_manifest_sha256"),("test_manifest.csv","test_manifest_sha256"),("data.yaml","yaml_sha256"),("reference_config.json","reference_config_sha256")):
        require(digest(run/name)==p[key],"Frozen file changed: "+name)
    require(digest(PREVIOUS/"test_manifest.csv")==p["previous_test_manifest_sha256"],"Previous test manifest changed")
    require(t.js(run/"checkpoint_manifest.json")==manifest(),"Checkpoint manifest changed")
    return p,ensure_test_manifest(run)

def canonical_predictions(raw,rs):
    """Native Ultralytics JSON is original-size xywh. Preserve exact filenames."""
    lookup={}
    for r in rs:
        name=Path(r["image"]).name;stem=Path(name).stem
        aliases={stem,name}
        if stem.isdecimal():aliases.add(str(int(stem)))
        for a in aliases:
            require(a not in lookup or lookup[a]==name,"Ambiguous image id: "+a)
            lookup[a]=name
    out=[]
    for p in raw:
        key=str(p.get("file_name",p["image_id"]))
        key=Path(key).name
        require(key in lookup,"Unknown prediction image id: "+key)
        x,y,w,h=map(float,p["bbox"]);score=float(p["score"])
        require(all(math.isfinite(v) for v in (x,y,w,h,score)) and 0<=score<=1 and w>=0 and h>=0,"Invalid predicted box")
        out.append({"image":lookup[key],"bbox_xywh":[x,y,w,h],"score":score,"class":0})
    return out

def native(run,attempt,m):
    from ultralytics import YOLO,RTDETR
    if m["id"]=="sar_nano":
        import run_s2shipnet_sar_nano_reimpl_v1
    elif m["id"]=="msfa":
        import run_s2shipnet_msfa_reimpl_v2
    cls=RTDETR if m["id"]=="rtdetr_l" else YOLO
    model=cls(str(ROOT/m["checkpoint"]))
    observed={}
    def end(v):
        observed["seen"]=int(v.seen);observed["split"]=str(v.args.split)
        observed["dataset_length"]=len(v.dataloader.dataset)
        nt=getattr(v,"nt_per_class",None)
        if nt is None:nt=getattr(v.metrics,"nt_per_class",None)
        if nt is not None:observed["instances"]=int(sum(int(x) for x in nt))
    model.add_callback("on_val_end",end)
    cfg=dict(PROTOCOL)
    if m["id"]=="rtdetr_l":cfg["rect"]=False
    result=model.val(data=str(run/"data.yaml"),project=str(attempt),name="evaluation",**cfg)
    require(observed.get("seen")==147 and observed.get("dataset_length")==147 and observed.get("split")=="test","Wrong native test loader: "+str(observed))
    if "instances" in observed:require(observed["instances"]==1175,"Wrong native instance count")
    r=result.results_dict
    p,rec=float(r["metrics/precision(B)"]),float(r["metrics/recall(B)"])
    md={"precision":p,"recall":rec,"f1":2*p*rec/(p+rec) if p+rec else 0.,
        "map50":float(r["metrics/mAP50(B)"]),"map50_95":float(r["metrics/mAP50-95(B)"])}
    raw=attempt/"evaluation/predictions.json"
    if not raw.exists():
        require(md["map50"]==0,"Missing predictions despite positive AP")
        raw.parent.mkdir(parents=True,exist_ok=True);t.save(raw,[])
    info={"settings":cfg,"observed":observed,"speed_ms_per_image":{k:float(v) for k,v in result.speed.items()},
          "native_prediction_file":str(raw.relative_to(run)),"native_prediction_sha256":digest(raw)}
    preds=t.js(raw)
    del model,result
    return met(md),preds,info

def custom(run,attempt,m):
    import torch
    import numpy as np
    from torchvision.ops import box_iou
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class
    from ultralytics.utils.ops import scale_boxes
    name=m["id"]
    ck=torch.load(ROOT/m["checkpoint"],map_location="cpu",weights_only=False)
    require(ck["epoch"]==m["selected_epoch"] and ck["model_name"]==name,"Custom checkpoint metadata mismatch")
    model,_=t.build_custom(name,False,ck["config"])
    model.load_state_dict(ck["state"],strict=True);del ck
    model=model.cuda().eval()
    dl=t.loader(run,"test",1)
    context=SimpleNamespace(iouv=torch.linspace(.5,.95,10,device="cuda"))
    tp,sc,pc,gt=[],[],[],[]
    images=set();instances=0;raw=[]
    with torch.inference_mode():
        for batch in dl:
            x,targets,truths=t.unpack(batch,name)
            predictions=t.infer_custom(model,name,x)
            require(len(predictions)==len(truths)==len(batch["im_file"]),"Custom output count mismatch")
            for i,((boxes,scores),truth) in enumerate(zip(predictions,truths)):
                path=Path(batch["im_file"][i]).resolve()
                require(path not in images,"Duplicate inference")
                images.add(path);instances+=len(truth)
                boxes=boxes.float();scores=scores.float()
                require(torch.isfinite(boxes).all().item() and torch.isfinite(scores).all().item(),"Nonfinite prediction")
                keep=(scores>=.001)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
                boxes,scores=boxes[keep],scores[keep]
                order=scores.argsort(descending=True)[:300]
                boxes,scores=boxes[order],scores[order]
                pred_cls=torch.zeros(len(boxes),device="cuda");true_cls=torch.zeros(len(truth),device="cuda")
                correct=BaseValidator.match_predictions(context,pred_cls,true_cls,box_iou(truth.float(),boxes))
                tp.append(correct.cpu().numpy());sc.append(scores.cpu().numpy())
                pc.append(pred_cls.cpu().numpy());gt.append(true_cls.cpu().numpy())
                b=scale_boxes(x.shape[2:],boxes.clone(),batch["ori_shape"][i],ratio_pad=batch["ratio_pad"][i])
                b[:,2:]-=b[:,:2]
                for coords,score in zip(b.cpu().tolist(),scores.cpu().tolist()):
                    raw.append({"image_id":path.stem,"file_name":path.name,"bbox":coords,"score":score,"category_id":0})
    require(images=={p.resolve() for p in t.images(run/"dataset/test/images")} and instances==1175,"Custom test coverage differs")
    a,b,c,d=map(np.concatenate,(tp,sc,pc,gt))
    if len(b)==0 or not a.any():md=dict.fromkeys(KEYS,0.)
    else:
        ap=ap_per_class(a,b,c,d,plot=False)
        p,r=float(np.mean(ap[2])),float(np.mean(ap[3]));arr=np.asarray(ap[5])
        md={"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,"map50":float(arr[:,0].mean()),"map50_95":float(arr.mean())}
    rawpath=attempt/"raw_predictions.json";t.save(rawpath,raw)
    del model,dl
    return met(md),raw,{"settings":{"imgsz":1024,"batch":1,"rect":False,"conf":.001,"max_det":300,"iou":.7 if name!="detr" else None,
              "split":"test","native_nms":name!="detr"},"observed":{"seen":len(images),"instances":instances},
              "native_prediction_file":str(rawpath.relative_to(run)),"native_prediction_sha256":digest(rawpath)}

def reuse(run,attempt,m):
    tag="E0" if m["id"]=="yolov12n" else "E3"
    paths=list((PREVIOUS/"Table3"/tag).glob("*/result.json"))
    require(len(paths)==1,"Need unique existing test report: "+tag)
    r=t.js(paths[0])
    require(r["status"]=="PASSED" and r["test_evaluated"] is True and r["training_performed"] is False
        and r["checkpoint_sha256"]==m["sha256"] and r["protocol_sha256"]==digest(PREVIOUS/"protocol.json")
        and r["selected_epoch"]==m["selected_epoch"] and r["images"]==147 and r["instances"]==1175
        and r["settings"]==PROTOCOL,"Existing E0/E3 test provenance differs")
    pp=Path(r["predictions"])
    require(digest(pp)==r["predictions_sha256"],"Reused predictions changed")
    dest=attempt/"raw_predictions.json";t.copy(pp,dest,r["predictions_sha256"])
    return met(r),t.js(dest),{"settings":r["settings"],"observed":r["observed"],
       "reused_test_report":str(paths[0].relative_to(ROOT)),"reused_test_report_sha256":digest(paths[0]),
       "native_prediction_file":str(dest.relative_to(run)),"native_prediction_sha256":digest(dest)}

def summary(run,reports):
    ordered=sorted(reports,key=lambda r:ORDER.index(r["id"]))
    fields=[]
    for r in ordered:
        fields.append({"id":r["id"],"method":r["method"],"training_epochs":r["training_epochs"],"selected_epoch":r["selected_epoch"],
                       **{k+"_pct":f"{100*r[k]:.4f}" for k in KEYS},"checkpoint_sha256":r["checkpoint_sha256"],
                       "predictions":r["predictions"],"predictions_sha256":r["predictions_sha256"],
                       "training_status":r["training_status"]})
    if fields:
        dest=run/("summary_"+t.stamp()+".csv");t.csvout(dest,fields)
        print("\nTABLE 2 INDEPENDENT SSTD TEST (percent)\nModel | Epoch | P | R | F1 | mAP50 | mAP50:95",flush=True)
        for r in ordered:print(r["id"],r["selected_epoch"],*[f"{100*r[k]:.2f}" for k in KEYS],flush=True)
        print("SUMMARY:",dest,flush=True)

def evaluate(run):
    import torch
    protocol,rs=check(run);models=t.js(run/"checkpoint_manifest.json")
    reports=[];failures=[]
    for m in models:
        name=m["id"]
        paths=list((run/"models"/name).glob("*/result.json"))
        require(len(paths)<=1,"Ambiguous successful test reports")
        if paths:
            r=t.js(paths[0]);require(r["status"]=="PASSED" and r["checkpoint_sha256"]==m["sha256"]
             and r["protocol_sha256"]==digest(run/"protocol.json") and digest(run/r["predictions"])==r["predictions_sha256"],
             "Existing result provenance differs")
            reports.append(r);print("REUSE ALREADY EVALUATED:",name,flush=True);continue
        attempt=run/"models"/name/t.stamp();attempt.mkdir(parents=True,exist_ok=False)
        print("INDEPENDENT TEST:",name,"selected epoch",m["selected_epoch"],flush=True)
        start=time.perf_counter()
        try:
            t.seed()
            if name in t.FROZEN:md,raw,info=reuse(run,attempt,m)
            elif name in t.CUSTOM:md,raw,info=custom(run,attempt,m)
            else:md,raw,info=native(run,attempt,m)
            predictions=canonical_predictions(raw,rs)
            pred=attempt/"predictions_original_xywh.json";t.save(pred,predictions)
            report={"status":"PASSED","id":name,"method":m["method"],"training_epochs":m["training_epochs"],
                "selected_epoch":m["selected_epoch"],"training_status":m["training_status"],
                "checkpoint":m["checkpoint"],"checkpoint_sha256":m["sha256"],"protocol_sha256":digest(run/"protocol.json"),
                "images":147,"instances":1175,**md,**info,"predictions":str(pred.relative_to(run)),
                "predictions_sha256":digest(pred),"test_evaluated":True,"training_performed":False,
                "seconds":time.perf_counter()-start}
            t.save(attempt/"result.json",report);reports.append(report);print(json.dumps(report,indent=2),flush=True)
        except Exception as exc:
            t.save(attempt/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()})
            print("FAILED (preserved):",name,repr(exc),flush=True);failures.append(name)
        finally:
            gc.collect();torch.cuda.empty_cache()
    summary(run,reports)
    require(len(reports)==10,"Incomplete Table 2: "+str(failures)+"; resume same --run after fixing.")
    if not (run/"completion.json").exists():
        t.save(run/"completion.json",{"status":"PASSED","models":10,"images":147,"instances":1175,"protocol_sha256":digest(run/"protocol.json")})
    print("TABLE 2 INDEPENDENT TEST COMPLETE:",run,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","evaluate","all"))
    p.add_argument("--run",type=Path)
    a=p.parse_args()
    if a.mode in ("prepare","all"):
        run=prepare()
        if a.mode=="all":evaluate(run)
    else:
        require(a.run is not None,"--run is required")
        evaluate((ROOT/a.run).resolve())

if __name__=="__main__":main()
