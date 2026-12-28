#!/usr/bin/env python3
"""Recover Table 2 without retraining completed models; optional DETR-only retry.

Run from the original S2-ShipNet-Code project. Original scripts and artifacts
remain untouched. All selection uses validation mAP50; NO held-out inference.
"""
from __future__ import annotations
import argparse, csv, gc, json, math, shutil, time, traceback, zipfile
from pathlib import Path
import run_s2shipnet_table2_v1 as t
import continue_s2shipnet_table2_earlystop_v1 as c

NATIVE_RUNS = {
    "yolov8n": ("20261227T021958739891Z_6cfaf1f6",21,6),
    "rtdetr_l": ("20261227T022536971389Z_37ce40bb",42,27),
}
RETINA_RUN = "20261227T031905151470Z_86670d33"
DETR_FAILED_RUN = "20261227T050217722481Z_3b4529eb"
METRICS = c.METRICS
SCRIPT = Path(__file__).resolve()

def validate_finite_state(state):
    import torch
    t.require(isinstance(state,dict) and bool(state),"Missing state dictionary")
    for key,v in state.items():
        if torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()):
            t.require(torch.isfinite(v).all().item(),"Nonfinite checkpoint tensor: "+key)

def validated_rows(path,native=False):
    rows=t.rows(path);t.require(bool(rows),"Missing completed epochs")
    for i,row in enumerate(rows,1):
        t.require(int(float(row["epoch"]))==i,"Noncontiguous epochs")
        if native:t.metric_row(row)
        else:
            t.require(int(float(row["train_batches"]))==1604,"Incomplete training epoch")
            t.require(math.isfinite(float(row["train_loss"])),"Nonfinite recorded loss")
            t.require(all(math.isfinite(float(row[k])) and 0<=float(row[k])<=1 for k in METRICS),"Invalid recorded metrics")
    return rows

def verify_native(s,base,name):
    import torch
    stamp,actual,ep=NATIVE_RUNS[name]
    run=base/"full"/name/stamp
    r=t.js(run/"completion.json")
    t.require(r["status"]=="PASSED" and r["model"]==name,"Unexpected completion")
    t.require(r["source_sha256"]==t.sha(Path(c.__file__).resolve()),"Continuation source differs")
    t.require(r["new_protocol_sha256"]==t.sha(base/"protocol.json") and r["original_protocol_sha256"]==t.sha(s/"protocol.json"),"Protocol mismatch")
    t.require(r["training_epochs"]==actual and r["selected_epoch"]==ep,"Unexpected epoch")
    t.require(r["initial_sha256"]==t.completed(s,"pilot",name)["initial_sha256"],"Initialization mismatch")
    rows=validated_rows(run/"training/results.csv",True)
    best=max(rows,key=lambda x:float(x["metrics/mAP50(B)"]))
    t.require(len(rows)==actual and int(float(best["epoch"]))==ep,"CSV/selection mismatch")
    t.require(all(abs(r[k]-v)<1e-9 for k,v in t.metric_row(best).items()),"Metric mismatch")
    path=t.ROOT/r["checkpoint"]
    original=run/"training/weights"/f"epoch{ep-1}.pt"
    t.require(t.sha(path)==r["sha256"]==t.sha(original),"Selected weights mismatch")
    ck=torch.load(path,map_location="cpu",weights_only=False)
    t.require(int(ck["epoch"])==ep-1,"Checkpoint epoch mismatch")
    m=ck.get("ema")
    if m is None:m=ck.get("model")
    t.require(m is not None,"Checkpoint model missing")
    validate_finite_state(m.state_dict())
    del ck,m
    failure=t.js(run/"failure.json")
    t.require("NameError" in failure["error"] and "json" in failure["error"],"Unexpected original failure")
    print("VERIFIED",name,actual,"epochs, best",ep,"| completion already saved",flush=True)
    return {**r,"original_run":str(run.relative_to(t.ROOT)),
            "report_verified_after_print_error":True,"original_failure":failure["error"]}

def recover_retina(s,base,out):
    import torch
    run=base/"full/retinanet"/RETINA_RUN
    failure=t.js(run/"failure.json")
    t.require("Nonfinite custom loss" in failure["error"],"Unexpected RetinaNet failure")
    rows=validated_rows(run/"results.csv")
    t.require(len(rows)==48,"Unexpected number of completed RetinaNet epochs")
    for row in rows:
        path=run/"weights"/f"epoch{int(row['epoch']):03d}.pt"
        t.require(path.is_file() and zipfile.is_zipfile(path),"Incomplete weights: "+str(path))
    best=max(rows,key=lambda x:float(x["map50"]));ep=int(best["epoch"])
    t.require(ep==41,"Best validation epoch differs from logged epoch 41")
    source=run/"weights"/f"epoch{ep:03d}.pt"
    c.validate_custom_ckpt(source,best,"retinanet")
    ck=torch.load(source,map_location="cpu",weights_only=False)
    validate_finite_state(ck["state"])
    pilot=t.completed(s,"pilot","retinanet")
    t.require(pilot is not None,"Missing original pilot")
    initial=s/"initial_assets/retinanet/initial_state.pt"
    t.require(t.sha(initial)==pilot["initial_sha256"],"Initialization mismatch")
    t.seed()
    model,_=t.build_custom("retinanet",False,ck["config"])
    model.load_state_dict(ck["state"],strict=True);del ck
    parameters=sum(p.numel() for p in model.parameters())
    model=model.cuda().eval()
    replay=t.evaluate_custom(model,"retinanet",t.loader(s,"val",1))
    metrics={k:float(best[k]) for k in METRICS}
    # Report differences, do not select another model from replay.
    differences={k:float(replay[k])-metrics[k] for k in METRICS}
    del model;gc.collect();torch.cuda.empty_cache()
    t.require(max(abs(v) for v in differences.values())<=.005,
              "Validation replay differs by more than 0.5 percentage points: "+str(differences))
    dest=out/"retinanet";dest.mkdir()
    target=dest/f"best_map50_epoch{ep:03d}.pt";t.copy(source,target,t.sha(source))
    shutil.copy2(run/"results.csv",dest/"original_results.csv")
    shutil.copy2(run/"failure.json",dest/"original_failure.json")
    r={"status":"PASSED_RECOVERY","model":"retinanet","method":t.LABELS["retinanet"],
        "training_status":"FAILED_NONFINITE_LOSS_AFTER_48_COMPLETED_EPOCHS",
        "planned_epochs":100,"training_epochs":len(rows),"selected_epoch":ep,**metrics,
        "checkpoint":str(target.relative_to(t.ROOT)),"sha256":t.sha(target),
        "initial_sha256":pilot["initial_sha256"],"parameters":parameters,
        "batch":1,"nominal_accumulation":64,"backend":"torchvision",
        "original_run":str(run.relative_to(t.ROOT)), "validation_replay":replay,
        "validation_replay_minus_original":differences,"test_evaluated":False,
        "source_sha256":t.sha(SCRIPT),"original_failure":failure["error"]}
    t.save(dest/"selection_report.json",r)
    print("RECOVERED RetinaNet | 48 completed epochs | selected",ep,
          "| mAP50",round(100*r["map50"],4),flush=True)
    return r

def recover(s,base):
    out=s/"recovery_v2"/t.stamp();out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,out/"source_snapshot.py")
    print("RECOVERY RUN:",out,flush=True)
    results=[t.completed(s,"full","yolov11n"),c.recover_faster(s,base)]
    t.require(results[0] is not None,"Missing original YOLOv11n completion")
    for name in NATIVE_RUNS:results.append(verify_native(s,base,name))
    results.append(recover_retina(s,base,out))
    for r in results:
        t.require(t.sha(t.ROOT/r["checkpoint"])==r["sha256"],"Selected checkpoint changed")
    failed=base/"full/detr"/DETR_FAILED_RUN
    t.require((failed/"failure.json").is_file(),"Missing DETR failure record")
    selected={"status":"SEVEN_MODELS_READY_DETR_EXCLUDED_PENDING_RETRY",
              "models":results,"reused":t.FROZEN,
              "detr":{"status":"FAILED_NUMERICAL_INSTABILITY","training_epochs":2,
                      "original_run":str(failed.relative_to(t.ROOT)),
                      "reason":"NaN bounding-box predictions during training; no successful full comparison model"},
              "test_evaluation_performed":False}
    t.save(out/"recovery_summary.json",selected)
    print("RECOVERY COMPLETE: VALIDATION ONLY",flush=True)
    print("Model | Actual epochs | Selected epoch | P | R | F1 | mAP50 | mAP50:95")
    for r in results:
        print(r["model"],r["training_epochs"],r["selected_epoch"],
              *[f"{100*r[k]:.2f}" for k in METRICS],flush=True)
    print("REUSED: YOLOv12n and S2-ShipNet, no retraining.",flush=True)
    print("DETR: FAILED, NOT INCLUDED IN SUCCESSFUL MODEL LIST.",flush=True)
    print("REPORT:",out/"recovery_summary.json",flush=True)

def retry_detr(s,base,epochs):
    """Fresh attempt with a detector-specific stable optimization schedule."""
    import torch
    past=base/"full/detr"/DETR_FAILED_RUN
    t.require((past/"failure.json").is_file(),"Original DETR failure not preserved")
    run=s/"detr_stable_retry_v2"/t.stamp();run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    t.seed()
    print("DETR STABLE RETRY:",run,flush=True)
    start=time.perf_counter()
    try:
        model,config,asset=t.custom_initial(s,"detr")
        pilot=t.completed(s,"pilot","detr")
        t.require(t.sha(asset)==pilot["initial_sha256"],"DETR initialization mismatch")
        model=model.cuda()
        backbone=[];rest=[]
        for k,p in model.named_parameters():
            if not p.requires_grad:continue
            (backbone if "backbone" in k else rest).append(p)
        t.require(bool(backbone) and bool(rest),"Missing backbone/head parameter groups")
        ref=t.js(s/"reference_config.json");acc=int(ref.get("nbs",64))
        wd=float(ref["weight_decay"]);lrf=float(ref["lrf"]);warmup=3.0
        optimizer=torch.optim.AdamW([{"params":backbone,"lr":1e-5,"base_lr":1e-5},
                                     {"params":rest,"lr":1e-4,"base_lr":1e-4}],
                                     weight_decay=wd,betas=(.9,.999))
        protocol={"reason":"Original FP16 training generated NaN boxes. Fresh retry from frozen initial state.",
                  "precision":"FP32 forward, loss, parameters and optimizer; no autocast or gradient scaler",
                  "lr_backbone":1e-5,"lr_other":1e-4,"weight_decay":wd,"betas":[.9,.999],
                  "gradient_clip_norm":.1,"warmup_epochs":warmup,"microbatch":1,
                  "nominal_accumulation":acc,"max_epochs":epochs,"patience":15,"minimum_epochs":min(20,epochs),
                  "selection":"validation mAP50","imgsz":1024,"train_images":1604,"val_images":149,
                  "source_sha256":t.sha(SCRIPT),"original_protocol_sha256":t.sha(s/"protocol.json"),
                  "initial_sha256":t.sha(asset),"test_evaluated":False}
        t.save(run/"protocol.json",protocol)
        dl=t.loader(s,"train",1);vl=t.loader(s,"val",1);steps=len(dl)
        t.require(steps==1604,"Unexpected training steps")
        weights=run/"weights";weights.mkdir();best=None;bestfile=None
        optimizer.zero_grad(set_to_none=True)
        for ep in range(1,epochs+1):
            model.train()
            for module in model.modules():
                if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
            loss_sum=0.0
            for j,batch in enumerate(dl):
                x,y,_=t.unpack(batch,"detr")
                progress=ep-1+j/steps
                factor=max(.01,min(1.,progress/warmup)) if progress<warmup else max(lrf,1-(progress-warmup)/max(epochs-warmup,1)*(1-lrf))
                for group in optimizer.param_groups:group["lr"]=group["base_lr"]*factor
                size=min(acc,steps-(j//acc)*acc)
                result=model(pixel_values=t.detr_image(x),labels=y)
                loss=result.loss
                t.require(torch.isfinite(loss).item(),"Nonfinite DETR loss")
                t.require(torch.isfinite(result.pred_boxes).all().item() and torch.isfinite(result.logits).all().item(),"Nonfinite DETR outputs")
                (loss/size).backward()
                if (j+1)%acc==0 or j+1==steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                loss_sum+=float(loss.detach())
                if ep==1 and (j+1)%200==0:print(f"DETR first epoch: {j+1}/{steps} finite steps",flush=True)
            validate_finite_state(model.state_dict())
            metrics=t.evaluate_custom(model,"detr",vl)
            record={"epoch":ep,"train_batches":steps,"train_loss":loss_sum/steps,**metrics}
            t.require(all(math.isfinite(v) for v in record.values()),"Nonfinite epoch metrics")
            path=weights/f"epoch{ep:03d}.pt"
            torch.save({"epoch":ep,"state":model.state_dict(),"config":config,"metrics":metrics,"model_name":"detr"},path)
            with (run/"results.csv").open("x" if ep==1 else "a",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(record))
                if ep==1:w.writeheader()
                w.writerow(record)
            if best is None or metrics["map50"]>best["map50"]:best=record;bestfile=path
            stop=c.should_stop(ep,best["epoch"],15,min(20,epochs))
            if ep%10==0 or stop or ep==epochs:
                torch.save({"epoch":ep,"model_checkpoint":str(path),"optimizer":optimizer.state_dict()},weights/f"optimizer_epoch{ep:03d}.pt")
            print(f"DETR stable epoch {ep}/{epochs} loss={record['train_loss']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f} mAP50={metrics['map50']:.4f} mAP50:95={metrics['map50_95']:.4f} best={best['epoch']} time={(time.perf_counter()-start)/60:.1f}min",flush=True)
            if stop:break
        dest=run/"selected_map50";dest.mkdir()
        dst=dest/f"best_map50_epoch{best['epoch']:03d}.pt";t.copy(bestfile,dst,t.sha(bestfile))
        r={"status":"PASSED","model":"detr","method":t.LABELS["detr"],
           "training_epochs":ep,"planned_epochs":epochs,"selected_epoch":best["epoch"],
           **{k:best[k] for k in METRICS},"checkpoint":str(dst.relative_to(t.ROOT)),
           "sha256":t.sha(dst),"initial_sha256":t.sha(asset),"backend":"transformers",
           "parameters":sum(p.numel() for p in model.parameters()),"batch":1,
           "nominal_accumulation":acc,"training_status":"EARLY_STOPPED" if ep<epochs else "COMPLETED_BUDGET",
           "protocol_sha256":t.sha(run/"protocol.json"),"source_sha256":t.sha(SCRIPT),
           "test_evaluated":False,"seconds":time.perf_counter()-start}
        t.save(run/"completion.json",r);print(json.dumps(r,indent=2),flush=True)
    except BaseException as exc:
        t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("recover","retry-detr"))
    p.add_argument("--epochs",type=int,default=100,help="Only for fresh DETR retry; actual budget recorded")
    a=p.parse_args()
    t.require(1<=a.epochs<=100,"Invalid DETR budget")
    c.ensure_no_original_runner()
    s=(t.ROOT/c.SUITE).resolve();t.verify(s)
    base=s/"earlystop_continuation_v1"
    original=t.js(base/"protocol.json")
    t.require(original["source_sha256"]==t.sha(Path(c.__file__).resolve()),"Original continuation script changed")
    t.require(original["original_source_sha256"]==t.sha(Path(t.__file__).resolve()),"Original training source changed")
    if a.mode=="recover":recover(s,base)
    else:retry_detr(s,base,a.epochs)
    print("NO HELD-OUT TEST INFERENCE.",flush=True)

if __name__=="__main__":main()
