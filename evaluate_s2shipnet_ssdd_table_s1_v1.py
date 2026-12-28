#!/usr/bin/env python3
"""Independent SSDD Table S1 evaluation, frozen validation-selected checkpoints.
No further training, no target-test selection, all ten models evaluated anew.
Metric and native inference implementation follows the previously verified SSTD Table 2 evaluator.
"""
from __future__ import annotations
import argparse, gc, json, math, shutil, traceback, time
from pathlib import Path
from types import SimpleNamespace
import run_s2shipnet_table2_v1 as t
import run_s2shipnet_ssdd_comparison_v1 as ssdd
import evaluate_s2shipnet_tables3_4_v1 as prior

ROOT=t.ROOT
SCRIPT=Path(__file__).resolve()
DATA=ROOT/"results/ssdd_table_s1_v1/20261227_185546_330476"
COMPARISON=DATA/"comparison_v1/campaigns/20261227T110341688171Z_6ebed804"
PROPOSED=DATA/"proposed_v2_100epochs/20261227T164425607851Z_c1fa429f"
FINAL=PROPOSED/"final/20261227T175447125619Z_40c901c4/completion.json"
OUT=ROOT/"results/independent_test_ssdd_table_s1_v1"
KEYS=("precision","recall","f1","map50","map50_95")
ORDER=("faster_rcnn","retinanet","detr","yolov8n","yolov11n","yolov12n","rtdetr_l","msfa","sar_nano","s2shipnet")
EXPECTED={"faster_rcnn":(32,17),"retinanet":(59,44),"detr":(41,26),"yolov8n":(64,49),
          "yolov11n":(82,67),"yolov12n":(83,68),"rtdetr_l":(54,39),
          "msfa":(64,49),"sar_nano":(48,33),"s2shipnet":(60,45)}
DATA_SHA="332ad303ef0c3d8ab955f29bc6974888ff06224a38a1d80c812085e6905f9d72"
MANIFEST_SHA="13101e6fa1bf73d69dff0ecd463335e108e6316e21c7cbd0fa2ccee46b15c040"
PROPOSED_SHA="77bbeb5a8ed1089795f8879fa9971fc71066b2bac92e1f7e2c0c64ef94a5e0e3"
FINAL_SHA="80e355a4650e9823a2ffa33a3f9bad08cae3f1e06f9d13f04f92dba30a56dfad"
PROTOCOL=dict(prior.PROTOCOL)

def require(ok,msg):t.require(ok,msg)
def digest(path):return t.sha(path)
def met(r):
    out={k:float(r[k]) for k in KEYS}
    require(all(math.isfinite(v) and 0<=v<=1 for v in out.values()),"Invalid metrics")
    return out

def manifest():
    c=t.js(COMPARISON/"summary.json")
    require(c["test_evaluated"] is False and not c["failures"] and len(c["successful"])==9,"Comparison campaign incomplete")
    require(digest(DATA/"protocol.json")==DATA_SHA and digest(DATA/"dataset_manifest.csv")==MANIFEST_SHA,"SSDD split changed")
    p=t.js(COMPARISON/"protocol.json")
    require(p["data_protocol_sha256"]==DATA_SHA and p["source_sha256"]==digest(ROOT/"run_s2shipnet_ssdd_comparison_v1.py") and p["test_evaluated"] is False,"Comparison protocol differs")
    require(p["reference_config_sha256"]==digest(DATA/"reference_config.json"),"Reference configuration differs")
    require(digest(PROPOSED/"protocol.json")==PROPOSED_SHA,"Proposed protocol changed")
    cfg=t.js(PROPOSED/"protocol.json")
    require(cfg["dataset_protocol_sha256"]==DATA_SHA and cfg["dataset_manifest_sha256"]==MANIFEST_SHA and cfg["stage1_epochs"]==100 and cfg["sstd_trained_weights_used"] is False and cfg["test_evaluation_performed"] is False,"Proposed training provenance differs")
    require(cfg["source_sha256"]==digest(PROPOSED/"source_snapshot.py"),"Proposed source snapshot changed")
    r=t.js(FINAL)
    require(r["campaign_protocol_sha256"]==PROPOSED_SHA and r["sha256"]==FINAL_SHA and r["stage"]=="final" and r["train_images"]==992 and r["manual_images"]==800 and r["pseudo_images"]==192,"Proposed final training report differs")
    records={r["model"]:r for r in c["successful"]}
    require(set(records)==set(ORDER)-{"s2shipnet"},"Missing comparison records")
    records["s2shipnet"]=r
    out=[]
    for name in ORDER:
        r=records[name]
        actual,ep=EXPECTED[name]
        require(r["status"]=="PASSED" and r["test_evaluated"] is False and (r["training_epochs"],r["selected_epoch"])==(actual,ep),"Unexpected result: "+name)
        if name!="s2shipnet":
            require(r==ssdd.completed(name,"full"),"Comparison completion differs: "+name)
            require(r["dataset_manifest_sha256"]==MANIFEST_SHA and r["dataset_protocol_sha256"]==DATA_SHA,"Wrong SSDD split")
        ck=ROOT/r["checkpoint"]
        require(ck.is_file() and digest(ck)==r["sha256"] and ck.name==f"best_map50_epoch{ep:03d}.pt","Checkpoint hash/path failed: "+name)
        require(ck.resolve().is_relative_to(DATA.resolve()),"Checkpoint outside SSDD campaign")
        m={"id":name,"method":r["method"],"training_epochs":actual,"selected_epoch":ep,"checkpoint":r["checkpoint"],"sha256":r["sha256"],
           "training_status":r.get("training_status","EARLY_STOPPED"),"backend":r["backend"],"validation":met(r)}
        out.append(m);print("PASS",name,"epoch",ep,flush=True)
    require(len({r["sha256"] for r in out})==10,"Duplicate checkpoint")
    return out

def ensure_test_manifest(run):
    rs=t.rows(run/"test_manifest.csv")
    require(len(rs)==232 and sum(int(r["instances"]) for r in rs)==546,"Wrong test counts")
    require(set(t.images(run/"dataset/test/images"))=={run/r["image"] for r in rs},"Unexpected test images")
    require(set((run/"dataset/test/labels").glob("*.txt"))=={run/r["label"] for r in rs},"Unexpected test labels")
    for r in rs:
        require(digest(run/r["image"])==r["image_sha256"] and digest(run/r["label"])==r["label_sha256"],"Test bytes changed")
    return rs

def prepare():
    import yaml
    runtime=ssdd.verify()
    models=manifest()
    data=t.js(DATA/"protocol.json")
    require(data["ship_counts"]["test"]==546 and digest(DATA/"data_test.yaml")==data["test_yaml_sha256"],"Original test configuration changed")
    allrows=t.rows(DATA/"dataset_manifest.csv")
    rs=[r for r in allrows if r["split"]=="test"]
    require(len(rs)==232 and sum(int(r["instances"]) for r in rs)==546,"Incorrect SSDD test counts")
    trainval=[r for r in allrows if r["split"] in ("train","val")]
    for k in ("image_sha256","pixel_sha256"):
        require(not {r[k] for r in rs}&{r[k] for r in trainval},"Test/train-val overlap")
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    print("TABLE S1 TEST RUN:",run,flush=True)
    try:
        shutil.copy2(SCRIPT,run/"evaluation_script_snapshot.py")
        t.save(run/"runtime.json",runtime)
        for k in ("images","labels"):(run/"dataset/test"/k).mkdir(parents=True)
        for r in rs:
            require(digest(DATA/r["image"])==r["image_sha256"] and digest(DATA/r["label"])==r["label_sha256"],"Original test manifest bytes differ")
            t.copy(DATA/r["image"],run/r["image"],r["image_sha256"])
            t.copy(DATA/r["label"],run/r["label"],r["label_sha256"])
        t.csvout(run/"test_manifest.csv",rs)
        ensure_test_manifest(run)
        shutil.copy2(DATA/"reference_config.json",run/"reference_config.json")
        with (run/"data.yaml").open("x") as f:
            yaml.safe_dump({"path":str(run/"dataset"),"train":str(DATA/"dataset/train/images"),
                            "val":str(DATA/"dataset/val/images"),"test":"test/images","nc":1,"names":{0:"ship"}},f,sort_keys=False)
        t.save(run/"checkpoint_manifest.json",models)
        t.save(run/"protocol.json",{"status":"FROZEN","source_sha256":digest(SCRIPT),"images":232,"instances":546,
          "settings":PROTOCOL,"selection":"fixed validation mAP50 checkpoints; no test selection",
          "data_protocol_sha256":DATA_SHA,"dataset_manifest_sha256":MANIFEST_SHA,
          "checkpoint_manifest_sha256":digest(run/"checkpoint_manifest.json"),
          "test_manifest_sha256":digest(run/"test_manifest.csv"),"yaml_sha256":digest(run/"data.yaml"),
          "reference_config_sha256":digest(run/"reference_config.json"),
          "note":"Same native inference and metrics as SSTD Table 2; YOLO rectangular, RT-DETR and custom backends square, same confidence floor .001 and max_det 300. No retraining or test selection."})
        print("PREPARATION PASSED: 10 checkpoints, 232 SSDD test images, 546 instances.",flush=True)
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
    require(observed.get("seen")==232 and observed.get("dataset_length")==232 and observed.get("split")=="test","Wrong native test loader: "+str(observed))
    if "instances" in observed:require(observed["instances"]==546,"Wrong native instance count")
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
    require(images=={p.resolve() for p in t.images(run/"dataset/test/images")} and instances==546,"Custom test coverage differs")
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
        print("\nTABLE S1 INDEPENDENT SSDD TEST (percent)\nModel | Epoch | P | R | F1 | mAP50 | mAP50:95",flush=True)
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
            if name in t.CUSTOM:md,raw,info=custom(run,attempt,m)
            else:md,raw,info=native(run,attempt,m)
            predictions=canonical_predictions(raw,rs)
            pred=attempt/"predictions_original_xywh.json";t.save(pred,predictions)
            report={"status":"PASSED","id":name,"method":m["method"],"training_epochs":m["training_epochs"],
                "selected_epoch":m["selected_epoch"],"training_status":m["training_status"],
                "checkpoint":m["checkpoint"],"checkpoint_sha256":m["sha256"],"protocol_sha256":digest(run/"protocol.json"),
                "images":232,"instances":546,**md,**info,"predictions":str(pred.relative_to(run)),
                "predictions_sha256":digest(pred),"test_evaluated":True,"training_performed":False,
                "seconds":time.perf_counter()-start}
            t.save(attempt/"result.json",report);reports.append(report);print(json.dumps(report,indent=2),flush=True)
        except Exception as exc:
            t.save(attempt/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()})
            print("FAILED (preserved):",name,repr(exc),flush=True);failures.append(name)
        finally:
            gc.collect();torch.cuda.empty_cache()
    summary(run,reports)
    require(len(reports)==10,"Incomplete Table S1: "+str(failures)+"; resume same --run after fixing.")
    if not (run/"completion.json").exists():
        t.save(run/"completion.json",{"status":"PASSED","models":10,"images":232,"instances":546,"protocol_sha256":digest(run/"protocol.json")})
    print("TABLE S1 INDEPENDENT TEST COMPLETE:",run,flush=True)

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
