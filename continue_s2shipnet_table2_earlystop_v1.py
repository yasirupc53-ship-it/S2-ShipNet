#!/usr/bin/env python3
"""Deadline-aware continuation of frozen Table 2 suite; TRAIN/VAL ONLY.

First stop the original full runner with Ctrl+C after an epoch print.
Recover completed Faster R-CNN epochs without rewriting original files.
Then run the other four models with a validation-mAP50 patience criterion.
The original 100-epoch protocol was changed after starting training; record
actual epochs, the deadline-driven decision, and all original artifacts.
No held-out test inference. Never claim an interrupted run reached 100 epochs.
"""
from __future__ import annotations
import argparse, csv, gc, math, shutil, sys, time, traceback, zipfile
from pathlib import Path
import run_s2shipnet_table2_v1 as t

SUITE=Path("results/table2_comparison_v1/20261226T220047163471Z_ab954ed2")
FRCNN_RUN=SUITE/"full/faster_rcnn/20261226T225910300304Z_fe00ebb0"
NEW_ORDER=("yolov8n","rtdetr_l","retinanet","detr")
MAX_EPOCHS=100
METRICS=("precision","recall","f1","map50","map50_95")
SCRIPT=Path(__file__).resolve()

def ensure_no_original_runner():
    # Avoid running two training processes on the same GPU or reading a live CSV.
    proc=Path("/proc")
    for item in proc.iterdir():
        if not item.name.isdigit():continue
        try:
            args=(item/"cmdline").read_bytes().split(b"\x00")
            argv=[x.decode(errors="replace") for x in args if x]
            if any(Path(x).name=="run_s2shipnet_table2_v1.py" for x in argv) and "full" in argv:
                raise RuntimeError("Original full runner still active (PID "+item.name+"). Stop it and wait for prompt.")
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass

def validate_custom_ckpt(path,row,name):
    import torch
    t.require(path.is_file(),"Checkpoint missing: "+str(path))
    ck=torch.load(path,map_location="cpu",weights_only=False)
    t.require(ck["model_name"]==name and int(ck["epoch"])==int(row["epoch"]),"Checkpoint model/epoch mismatch")
    for k in METRICS:t.require(abs(float(ck["metrics"][k])-float(row[k]))<1e-8,"Checkpoint/CSV metric mismatch: "+k)
    t.require(isinstance(ck["state"],dict) and len(ck["state"])>0,"State dict missing")
    n=sum(v.numel() for v in ck["state"].values() if hasattr(v,"numel"))
    del ck
    return n

def recover_faster(s,base):
    report=base/"faster_rcnn_recovery.json"
    if report.exists():
        r=t.js(report)
        t.require(t.sha(t.ROOT/r["checkpoint"])==r["sha256"],"Recovered checkpoint changed")
        return r
    old=t.completed(s,"full","faster_rcnn")
    if old is not None:
        r={**old,"recovery":False,"training_status":"COMPLETED_ORIGINAL_100"}
        t.save(report,r);return r
    run=(t.ROOT/FRCNN_RUN).resolve()
    t.require(run.parent==(s/"full/faster_rcnn").resolve(),"Wrong original run")
    t.require((run/"results.csv").is_file(),"Original metrics not found")
    rows=t.rows(run/"results.csv");valid=[];excluded=[]
    for i,row in enumerate(rows,1):
        try:
            ep=int(row["epoch"])
            t.require(ep==i,"Noncontiguous metric row")
            t.require(all(math.isfinite(float(row[k])) and 0<=float(row[k])<=1 for k in METRICS),"Invalid metrics")
            path=run/"weights"/f"epoch{ep:03d}.pt"
            # A partially written ZIP lacks a valid central directory. Check
            # every listed epoch without loading all model tensors.
            t.require(path.is_file() and zipfile.is_zipfile(path),"Incomplete epoch file")
            with zipfile.ZipFile(path) as z:
                t.require(any(n.endswith("/data.pkl") for n in z.namelist()),"Invalid Torch archive")
            valid.append(row)
        except Exception as exc:
            excluded.append({"row":i,"reason":repr(exc)});break
    t.require(valid,"No complete recoverable epoch")
    # Validate the last epoch payload, drop only an unreadable trailing epoch.
    while valid:
        last=valid[-1];path=run/"weights"/f"epoch{int(last['epoch']):03d}.pt"
        try:validate_custom_ckpt(path,last,"faster_rcnn");break
        except Exception as exc:excluded.append({"epoch":int(last["epoch"]),"reason":repr(exc)});valid.pop()
    t.require(valid,"No readable completed checkpoint")
    best=max(valid,key=lambda r:float(r["map50"]))
    ep=int(best["epoch"]);last=int(valid[-1]["epoch"])
    src=run/"weights"/f"epoch{ep:03d}.pt"
    validate_custom_ckpt(src,best,"faster_rcnn")
    dest=base/"recovered_faster_rcnn"/t.stamp();dest.mkdir(parents=True,exist_ok=False)
    target=dest/f"best_map50_epoch{ep:03d}.pt";t.copy(src,target,t.sha(src))
    shutil.copy2(run/"results.csv",dest/"original_results_snapshot.csv")
    if (run/"failure.json").exists():shutil.copy2(run/"failure.json",dest/"original_failure_snapshot.json")
    pilot=t.completed(s,"pilot","faster_rcnn")
    t.require(pilot is not None,"Original Faster R-CNN pilot missing")
    r={"status":"PASSED_RECOVERY","training_status":"STOPPED_EARLY_MANUALLY",
       "model":"faster_rcnn","method":t.LABELS["faster_rcnn"],"planned_epochs":100,
       "training_epochs":last,"selected_epoch":ep,**{k:float(best[k]) for k in METRICS},
       "checkpoint":str(target.relative_to(t.ROOT)),"sha256":t.sha(target),
       "initial_sha256":pilot["initial_sha256"],"parameters":pilot["parameters"],"batch":1,
       "backend":"torchvision","original_run":str(run.relative_to(t.ROOT)),
       "original_results_sha256":t.sha(run/"results.csv"),"excluded_incomplete_rows":excluded,
       "reason":"User stopped for deadline after validation plateau; not pre-planned 100-epoch completion.",
       "test_evaluated":False,"recovery":True}
    t.save(dest/"selection_report.json",r);t.save(report,r)
    print("FASTER R-CNN RECOVERED:",last,"completed epochs | selected epoch",ep,"| mAP50",100*r["map50"],flush=True)
    return r

def should_stop(epoch,best_epoch,patience,minimum):
    return epoch>=minimum and epoch-best_epoch>=patience

def train_native(s,run,name,batch,patience,minimum):
    import torch
    model,asset=t.initial_native(s,name)
    cfg=t.js(s/"reference_config.json");cfg.update(epochs=MAX_EPOCHS,batch=batch,save_period=1,patience=0,resume=False)
    cfg.pop("trainer",None)
    t.save(run/"requested_config.json",cfg)
    check={};state={"best":-1.0,"epoch":0,"last_seen":0,"stopped":False}
    def on_start(tr):
        trn={Path(p).resolve() for p in tr.train_loader.dataset.im_files}
        val={Path(p).resolve() for p in tr.test_loader.dataset.im_files}
        t.require(trn=={p.resolve() for p in t.images(s/"dataset/train/images")} and
                  val=={p.resolve() for p in t.images(s/"dataset/val/images")},"Actual dataset mismatch")
        check.update(train=len(trn),val=len(val),parameters=sum(p.numel() for p in tr.model.parameters()))
        t.save(run/"loader_check.json",check)
    def on_epoch(tr):
        ep=int(tr.epoch)+1
        if ep<=state["last_seen"]:return
        state["last_seen"]=ep
        m=tr.metrics
        t.require("metrics/mAP50(B)" in m,"Validation mAP50 unavailable")
        ap=float(m["metrics/mAP50(B)"]);t.require(math.isfinite(ap),"Nonfinite validation AP")
        if ap>state["best"]:
            state["best"]=ap;state["epoch"]=ep
        if should_stop(ep,state["epoch"],patience,minimum):
            state["stopped"]=True;tr.stop=True
            print(f"VALIDATION EARLY STOP: {name} epoch={ep} best={state['epoch']} mAP50={state['best']:.5f}",flush=True)
    model.add_callback("on_train_start",on_start)
    model.add_callback("on_fit_epoch_end",on_epoch)
    model.train(data=str(s/"data.yaml"),project=str(run),name="training",exist_ok=False,**cfg)
    t.require(check.get("train")==1604 and check.get("val")==149,"Loader validation missing")
    tr=run/"training";rs=t.rows(tr/"results.csv");actual=len(rs)
    t.require(1<=actual<=MAX_EPOCHS and [int(float(r["epoch"])) for r in rs]==list(range(1,actual+1)),"Noncontiguous training records")
    for r in rs:t.metric_row(r)
    best=max(rs,key=lambda r:float(r["metrics/mAP50(B)"]));ep=int(float(best["epoch"]))
    t.require(actual==MAX_EPOCHS or state["stopped"],"Unexpected termination before early-stop condition")
    orig=tr/"weights"/f"epoch{ep-1}.pt"
    ck=torch.load(orig,map_location="cpu",weights_only=False);t.require(ck["epoch"]==ep-1,"Checkpoint epoch mismatch");del ck
    dest=run/"selected_map50";dest.mkdir();dst=dest/f"best_map50_epoch{ep:03d}.pt";t.copy(orig,dst,t.sha(orig))
    return {"training_epochs":actual,"selected_epoch":ep,**t.metric_row(best),"checkpoint":str(dst.relative_to(t.ROOT)),
           "sha256":t.sha(dst),"initial_sha256":t.sha(asset),"parameters":check["parameters"],"batch":batch,"backend":"ultralytics",
           "training_status":"EARLY_STOPPED" if actual<MAX_EPOCHS else "COMPLETED_100"}

def train_custom(s,run,name,patience,minimum):
    import torch
    model,config,asset=t.custom_initial(s,name);model=model.cuda()
    dl=t.loader(s,"train",1);vl=t.loader(s,"val",1);ref=t.js(s/"reference_config.json")
    lr=float(ref["lr0"]);wd=float(ref["weight_decay"]);lrf=float(ref["lrf"]);acc=int(ref.get("nbs",64))
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd,betas=(float(ref.get("momentum",.937)),.999))
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    steps=len(dl);warmup=float(ref.get("warmup_epochs",3.0));optimizer.zero_grad(set_to_none=True)
    t.save(run/"requested_config.json",{"model":config,"planned_epochs":MAX_EPOCHS,"microbatch":1,"nominal_accumulation":acc,
        "optimizer":"AdamW","lr0":lr,"lrf":lrf,"weight_decay":wd,"warmup_epochs":warmup,"imgsz":1024,
        "early_stop_metric":"validation mAP50","patience":patience,"minimum_epochs":minimum,"test_evaluated":False})
    weights=run/"weights";weights.mkdir();metric_file=run/"results.csv";best=None;bestfile=None
    for ep in range(1,MAX_EPOCHS+1):
        model.train()
        for mod in model.modules():
            if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm):mod.eval()
        loss_sum=0.;n=0
        for j,batch in enumerate(dl):
            x,y,_=t.unpack(batch,name)
            progress=ep-1+j/steps
            factor=max(.01,min(1.,progress/max(warmup,.001))) if progress<warmup else (1-(ep-1)/MAX_EPOCHS)*(1-lrf)+lrf
            for g in optimizer.param_groups:g["lr"]=lr*factor
            group_size=min(acc,steps-(j//acc)*acc)
            with torch.autocast(device_type="cuda",dtype=torch.float16):loss=t.loss_for(model,name,x,y)
            t.require(torch.isfinite(loss).item(),"Nonfinite custom loss")
            scaler.scale(loss/group_size).backward()
            if (j+1)%acc==0 or j+1==steps:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            loss_sum+=float(loss.detach());n+=1
        t.require(n==steps,"Incomplete training epoch")
        metrics=t.evaluate_custom(model,name,vl)
        record={"epoch":ep,"train_batches":n,"train_loss":loss_sum/n,**metrics}
        t.require(all(math.isfinite(v) for v in record.values()),"Nonfinite metric")
        with metric_file.open("x" if ep==1 else "a",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(record))
            if ep==1:w.writeheader()
            w.writerow(record)
        path=weights/f"epoch{ep:03d}.pt"
        torch.save({"epoch":ep,"state":model.state_dict(),"config":config,"metrics":metrics,"model_name":name},path)
        if best is None or metrics["map50"]>best["map50"]:best=record;bestfile=path
        stop=should_stop(ep,best["epoch"],patience,minimum)
        if ep%10==0 or ep==MAX_EPOCHS or stop:
            torch.save({"epoch":ep,"model_checkpoint":str(path),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict()},weights/f"optimizer_epoch{ep:03d}.pt")
        print(f"{name} epoch {ep}/{MAX_EPOCHS} loss={record['train_loss']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f} mAP50={metrics['map50']:.4f} mAP50:95={metrics['map50_95']:.4f} best_epoch={best['epoch']}",flush=True)
        if stop:
            print("VALIDATION EARLY STOP:",name,"epoch",ep,"best",best["epoch"],flush=True);break
    sel=run/"selected_map50";sel.mkdir();dst=sel/f"best_map50_epoch{best['epoch']:03d}.pt";t.copy(bestfile,dst,t.sha(bestfile))
    return {"training_epochs":ep,"selected_epoch":best["epoch"],**{k:best[k] for k in METRICS},
            "checkpoint":str(dst.relative_to(t.ROOT)),"sha256":t.sha(dst),"initial_sha256":t.sha(asset),
            "batch":1,"nominal_accumulation":acc,"parameters":sum(p.numel() for p in model.parameters()),
            "backend":"transformers" if name=="detr" else "torchvision","training_status":"EARLY_STOPPED" if ep<MAX_EPOCHS else "COMPLETED_100"}

def prior_report(s,base,name):
    orig=t.completed(s,"full",name)
    if orig is not None:return orig
    hits=list((base/"full"/name).glob("*/completion.json"))
    t.require(len(hits)<=1,"Ambiguous continuation results")
    if not hits:return None
    r=t.js(hits[0]);t.require(r["new_protocol_sha256"]==t.sha(base/"protocol.json") and
        t.sha(t.ROOT/r["checkpoint"])==r["sha256"],"Continuation provenance changed")
    return r

def execute(s,base,name,patience,minimum):
    import torch
    prior=prior_report(s,base,name)
    if prior:
        print("SKIP already completed:",name,flush=True);return prior
    pilot=t.completed(s,"pilot",name);t.require(pilot is not None,"Missing successful pilot: "+name)
    run=base/"full"/name/t.stamp();run.mkdir(parents=True,exist_ok=False);t.seed()
    print("EARLY-STOP TRAINING:",name,run,flush=True);start=time.perf_counter()
    try:
        if name in t.NATIVE:r=train_native(s,run,name,pilot["batch"],patience,minimum)
        else:r=train_custom(s,run,name,patience,minimum)
        t.require(r["initial_sha256"]==pilot["initial_sha256"],"Initialization differs from pilot")
        r.update(status="PASSED",model=name,method=t.LABELS[name],planned_epochs=MAX_EPOCHS,
                 patience=patience,minimum_epochs=minimum,source_sha256=t.sha(SCRIPT),
                 new_protocol_sha256=t.sha(base/"protocol.json"),original_protocol_sha256=t.sha(s/"protocol.json"),
                 seconds=time.perf_counter()-start,test_evaluated=False)
        t.save(run/"completion.json",r);print(json.dumps(r,indent=2),flush=True);return r
    except BaseException as exc:
        t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise
    finally:gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patience",type=int,default=15)
    p.add_argument("--min-epochs",type=int,default=20)
    p.add_argument("--models",default="all",help="Comma-separated remaining model IDs")
    a=p.parse_args()
    t.require(1<=a.patience<=100 and 1<=a.min_epochs<=100,"Invalid stopping policy")
    ensure_no_original_runner()
    s=(t.ROOT/SUITE).resolve();t.verify(s)
    base=s/"earlystop_continuation_v1";base.mkdir(exist_ok=True)
    protocol={"source_sha256":t.sha(SCRIPT),"original_source_sha256":t.sha(Path(t.__file__).resolve()),
              "original_protocol_sha256":t.sha(s/"protocol.json"),"patience":a.patience,"minimum_epochs":a.min_epochs,
              "maximum_epochs":MAX_EPOCHS,"metric":"highest validation mAP50",
              "policy_change":"Deadline-driven after original Faster R-CNN 100-epoch experiment started. Actual epochs differ.",
              "test_evaluation_performed":False}
    if (base/"protocol.json").exists():t.require(t.js(base/"protocol.json")==protocol,"Continuation policy changed; preserve original")
    else:
        shutil.copy2(SCRIPT,base/"source_snapshot.py")
        t.save(base/"protocol.json",protocol)
    results=[]
    old=t.completed(s,"full","yolov11n")
    t.require(old is not None,"Original YOLOv11n completion missing");results.append(old)
    results.append(recover_faster(s,base))
    names=NEW_ORDER if a.models=="all" else tuple(a.models.split(","))
    t.require(names and len(set(names))==len(names) and set(names)<=set(NEW_ORDER),"Invalid model selection")
    failures=[]
    for name in names:
        try:results.append(execute(s,base,name,a.patience,a.min_epochs))
        except Exception as exc:
            failures.append({"model":name,"error":repr(exc)})
            print("MODEL FAILED (preserved, continuing):",name,repr(exc),flush=True)
    # Preserve the full provenance and all actual training budgets.
    t.save(base/("summary_"+t.stamp()+".json"),{"status":"COMPLETE" if not failures and len(results)==6 else "PARTIAL",
           "models":results,"failures":failures,"reused":t.FROZEN,"test_evaluation_performed":False})
    print("TABLE 2 CONTINUATION SUMMARY (validation only)",flush=True)
    print("Model | Actual epochs | Selected epoch | P | R | F1 | mAP50 | mAP50:95",flush=True)
    for r in results:
        print(r["model"],r["training_epochs"],r["selected_epoch"],*[f"{100*r[k]:.2f}" for k in METRICS],flush=True)
    for f in failures:print("FAILED:",f["model"],f["error"],flush=True)
    print("NO HELD-OUT TEST INFERENCE. Reports:",base,flush=True)

if __name__=="__main__":main()
