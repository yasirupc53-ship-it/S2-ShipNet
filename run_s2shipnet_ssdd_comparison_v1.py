#!/usr/bin/env python3
"""SSDD Table S1: nine comparison models, validation-only model selection.

Uses the already audited SSDD split and existing model implementations.
No SSTD-trained detector/encoder weights, no held-out test inference.
Every attempt is a new directory. Pilot/full initial weights are identical.
"""
from __future__ import annotations
import argparse,csv,gc,json,math,os,shutil,time,traceback
from pathlib import Path
import run_s2shipnet_table2_v1 as t

ROOT=t.ROOT
DATA=ROOT/"results/ssdd_table_s1_v1/20261227_185546_330476"
SSTD=ROOT/"results/table2_comparison_v1/20261226T220047163471Z_ab954ed2"
OUT=DATA/"comparison_v1"
SCRIPT=Path(__file__).resolve()
MODELS=("yolov12n","yolov11n","yolov8n","msfa","sar_nano","rtdetr_l","faster_rcnn","retinanet","detr")
NATIVE=set(MODELS)-set(t.CUSTOM)
LABELS={**t.LABELS,"yolov12n":"YOLOv12n","msfa":"MSFA-YOLO (paper-based reimplementation)",
        "sar_nano":"SAR-NanoShipNet (Fig.4 reimplementation)"}
MAX_EPOCHS=100
PATIENCE=15
MIN_EPOCHS=20
KEYS=("precision","recall","f1","map50","map50_95")

def verify():
    runtime=t.verify_runtime()
    p=t.js(DATA/"protocol.json")
    t.require(p["status"]=="PASSED_EXACT_AND_SCREEN" and p["counts"]==
        {"test":232,"val":116,"train":800,"excluded_train_duplicate_of_test":12},"Unexpected SSDD protocol")
    t.require(p["cross_split_exact_duplicates"]==0 and p["near_duplicate_candidates"]==0,"Unresolved duplicate candidates")
    for f,key in (("dataset_manifest.csv","manifest_sha256"),("data_train.yaml","train_yaml_sha256")):
        t.require(t.sha(DATA/f)==p[key],"SSDD artifact changed: "+f)
    rows=t.rows(DATA/"dataset_manifest.csv")
    hashes={}
    for split,count in (("train",800),("val",116)):
        rs=[r for r in rows if r["split"]==split]
        t.require(len(rs)==count,"Split count changed")
        for r in rs:
            t.require(t.sha(DATA/r["image"])==r["image_sha256"] and
                      t.sha(DATA/r["label"])==r["label_sha256"],"Training/validation bytes changed")
        t.require({(DATA/r["image"]).resolve() for r in rs}==set(t.images(DATA/"dataset"/split/"images")),"Image inventory changed")
        t.require({(DATA/r["label"]).resolve() for r in rs}==set((DATA/"dataset"/split/"labels").glob("*.txt")),"Label inventory changed")
        hashes[split]={r["pixel_sha256"] for r in rs}
    test_hashes={r["pixel_sha256"] for r in rows if r["split"]=="test"}
    t.require(not hashes["train"]&hashes["val"] and not hashes["train"]&test_hashes and not hashes["val"]&test_hashes,"Duplicate leakage")
    print("SSDD TRAIN/VAL AUDIT PASSED: 800 train / 116 val; no test inference",flush=True)
    return runtime

def reference_config():
    cfg=t.js(SSTD/"reference_config.json")
    t.require(cfg["imgsz"]==1024 and cfg["batch"]==4 and cfg["optimizer"]=="AdamW" and cfg["lr0"]==.001 and cfg["seed"]==42,"Reference config changed")
    return cfg

def frozen_native(name):
    from ultralytics import YOLO,RTDETR
    if name=="yolov12n":
        path=ROOT/"results/baseline_yolo12n/full/20261225T171119290442245Z/initial_weights.pt"
        pilot=ROOT/"results/baseline_yolo12n/pilot/20261225T170625Z/initial_weights.pt"
        t.require(t.sha(path)==t.sha(pilot),"Original COCO initial YOLOv12n differs")
    else:
        key="yolov8n" if name in ("msfa","sar_nano") else name
        folder=SSTD/"initial_assets"/key
        path=folder/t.NATIVE[key]
        t.require(t.sha(path)==t.js(folder/"initial.json")["sha256"],"Original COCO initial weights changed")
    cls=RTDETR if name=="rtdetr_l" else YOLO
    model=cls(str(path))
    t.require(len(model.names)==80,"Expected COCO initial asset, not a trained ship detector")
    return model,path

def save_selected(run,source,epoch):
    sel=run/"selected_map50";sel.mkdir()
    dst=sel/f"best_map50_epoch{epoch:03d}.pt";t.copy(source,dst,t.sha(source))
    return {"checkpoint":str(dst.relative_to(ROOT)),"sha256":t.sha(dst),"selected_epoch":epoch}

def native_train(run,name,mode):
    import torch
    epochs=1 if mode=="pilot" else MAX_EPOCHS
    model,asset=frozen_native(name)
    cfg=reference_config()
    batch=1 if name=="sar_nano" else 4
    cfg.update(epochs=epochs,batch=batch,device=0,amp=name not in ("msfa","sar_nano"),
               save_period=1,patience=0,resume=False,exist_ok=False,val=True,split="val")
    for k in ("trainer","data","project","name"):cfg.pop(k,None)
    trainer=None;expected_cls=None;assumptions=None
    if name=="sar_nano":
        import run_s2shipnet_sar_nano_reimpl_v1 as m
        trainer=m.NanoTrainer;expected_cls=m.NanoFig4Model;assumptions=dict(m.ASSUMPTIONS)
        assumptions["training"]="SSDD-only, 800 train / 116 validation, FP32 batch1, max100, early stop on validation AP50"
    if name=="msfa":
        import run_s2shipnet_msfa_reimpl_v2 as m
        trainer=m.MSFATrainer;expected_cls=m.MSFAFigModel;assumptions=dict(m.ASSUMPTIONS)
        assumptions["protocol"]="SSDD-only, 800 train / 116 validation, FP32 batch4, max100, early stop on validation AP50"
    if assumptions:t.save(run/"architecture_assumptions.json",assumptions)
    t.save(run/"requested_config.json",cfg)
    check={};state={"seen":0,"best":-1.,"epoch":0}
    def on_start(tr):
        m=tr.model
        t.require(next(m.parameters()).is_cuda,"GPU training required")
        if expected_cls:t.require(isinstance(m,expected_cls),"Unexpected custom architecture")
        train={Path(p).resolve() for p in tr.train_loader.dataset.im_files}
        val={Path(p).resolve() for p in tr.test_loader.dataset.im_files}
        t.require(train==set(t.images(DATA/"dataset/train/images")) and val==set(t.images(DATA/"dataset/val/images")),"Actual loader mismatch")
        check.update(train=len(train),val=len(val),parameters=sum(p.numel() for p in m.parameters()))
        t.save(run/"loader_check.json",check)
    def on_epoch(tr):
        ep=int(tr.epoch)+1
        if ep<=state["seen"]:return
        state["seen"]=ep
        if name=="msfa":
            import run_s2shipnet_msfa_reimpl_v2 as m
            loss=getattr(getattr(tr.model,"criterion",None),"bbox_loss",None)
            t.require(isinstance(loss,m.WiseBoxLoss) and loss.calls>0,"Wise-IoU not exercised")
        ap=float(tr.metrics["metrics/mAP50(B)"]);t.require(math.isfinite(ap),"Nonfinite val AP")
        if ap>state["best"]:state.update(best=ap,epoch=ep)
        if mode=="full" and ep>=MIN_EPOCHS and ep-state["epoch"]>=PATIENCE:
            tr.stop=True;print(f"VALIDATION EARLY STOP: {name} epoch={ep} best={state['epoch']} mAP50={state['best']:.5f}",flush=True)
    model.add_callback("on_train_start",on_start)
    model.add_callback("on_fit_epoch_end",on_epoch)
    kwargs={} if trainer is None else {"trainer":trainer}
    model.train(data=str(DATA/"data_train.yaml"),project=str(run),name="training",**kwargs,**cfg)
    t.require(check.get("train")==800 and check.get("val")==116,"Missing loader verification")
    tr=run/"training";rows=t.rows(tr/"results.csv");actual=len(rows)
    t.require(1<=actual<=epochs and [int(float(r["epoch"])) for r in rows]==list(range(1,actual+1)),"Unexpected epoch history")
    for r in rows:t.metric_row(r)
    r=max(rows,key=lambda r:float(r["metrics/mAP50(B)"]));ep=int(float(r["epoch"]))
    t.require(actual==epochs or (actual>=MIN_EPOCHS and actual-ep>=PATIENCE),"Unexpected training termination")
    src=tr/"weights"/f"epoch{ep-1}.pt"
    ck=torch.load(src,map_location="cpu",weights_only=False)
    t.require(ck["epoch"]==ep-1,"Checkpoint epoch mismatch")
    mdl=ck.get("ema")
    if mdl is None:mdl=ck.get("model")
    if expected_cls:t.require(isinstance(mdl,expected_cls),"Wrong selected model architecture")
    t.require(all(not v.is_floating_point() or torch.isfinite(v).all().item() for v in mdl.state_dict().values()),"Nonfinite checkpoint")
    del ck,mdl
    return {**save_selected(run,src,ep),**t.metric_row(r),"training_epochs":actual,
        "initial_sha256":t.sha(asset),"parameters":check["parameters"],"batch":batch,
        "backend":"ultralytics","assumptions":assumptions}

def custom_metrics(model,name,dl,expected=116):
    import numpy as np
    import torch
    from torchvision.ops import box_iou
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class
    from types import SimpleNamespace
    ctx=SimpleNamespace(iouv=torch.linspace(.5,.95,10,device="cuda"))
    model.eval();tp=[];score=[];pc=[];tc=[];seen=0
    with torch.inference_mode():
        for batch in dl:
            x,_,gt=t.unpack(batch,name)
            predictions=t.infer_custom(model,name,x)
            t.require(len(predictions)==len(gt),"Prediction count mismatch")
            for (boxes,scores),truth in zip(predictions,gt):
                boxes=boxes.float();scores=scores.float()
                t.require(torch.isfinite(boxes).all().item() and torch.isfinite(scores).all().item(),"Nonfinite output")
                keep=(scores>=.001)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
                boxes,scores=boxes[keep],scores[keep]
                if len(scores)>300:
                    idx=scores.topk(300).indices;boxes,scores=boxes[idx],scores[idx]
                c=torch.zeros(len(scores),device="cuda");gtc=torch.zeros(len(truth),device="cuda")
                tp.append(BaseValidator.match_predictions(ctx,c,gtc,box_iou(truth.float(),boxes)).cpu().numpy())
                score.append(scores.cpu().numpy());pc.append(c.cpu().numpy());tc.append(gtc.cpu().numpy());seen+=1
    t.require(seen==expected,"Unexpected evaluation size")
    tp,scores,pred_cls,true_cls=map(np.concatenate,(tp,score,pc,tc))
    if len(scores)==0 or not tp.any():return dict.fromkeys(KEYS,0.)
    ap=ap_per_class(tp,scores,pred_cls,true_cls,plot=False)
    p,r=float(np.mean(ap[2])),float(np.mean(ap[3]));a=np.asarray(ap[5])
    return dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,map50=float(a[:,0].mean()),map50_95=float(a.mean()))

def custom_initial(name):
    import torch
    folder=SSTD/"initial_assets"/name
    asset=folder/"initial_state.pt"
    t.require(t.sha(asset)==t.js(folder/"initial.json")["sha256"],"Original initial state changed")
    ck=torch.load(asset,map_location="cpu",weights_only=False)
    model,_=t.build_custom(name,False,ck["config"])
    model.load_state_dict(ck["state"],strict=True)
    return model,ck["config"],asset

def custom_train(run,name,mode):
    import torch
    epochs=1 if mode=="pilot" else MAX_EPOCHS
    model,config,asset=custom_initial(name);model=model.cuda().float()
    # Use identical data loading and augmentation implementation as SSTD.
    dl=t.loader(DATA,"train",1);vl=t.loader(DATA,"val",1)
    t.require(len(dl)==800 and len(vl)==116,"Custom loader count mismatch")
    ref=reference_config();acc=int(ref.get("nbs",64));wd=float(ref["weight_decay"]);lrf=float(ref["lrf"])
    # FP32 for all custom backends avoids earlier FP16 nonfinite losses.
    # Stable DETR settings reproduce the successful SSTD retry. RetinaNet
    # uses a conservative initial LR after earlier instability.
    if name=="detr":
        bb=[];head=[]
        for k,p in model.named_parameters():
            if p.requires_grad:(bb if "backbone" in k else head).append(p)
        t.require(bool(bb) and bool(head),"Missing DETR parameter groups")
        groups=[{"params":bb,"lr":1e-5,"base_lr":1e-5},{"params":head,"lr":1e-4,"base_lr":1e-4}]
        betas=(.9,.999);clip=.1
    else:
        lr=.0003 if name=="retinanet" else float(ref["lr0"])
        groups=[{"params":model.parameters(),"lr":lr,"base_lr":lr}]
        betas=(float(ref.get("momentum",.937)),.999);clip=10.
    optimizer=torch.optim.AdamW(groups,weight_decay=wd,betas=betas)
    cfg={"model":config,"precision":"FP32","optimizer":"AdamW","base_lrs":[g["base_lr"] for g in optimizer.param_groups],
        "betas":list(betas),"weight_decay":wd,"lrf":lrf,"gradient_clip_norm":clip,"batch":1,"nominal_accumulation":acc,
        "max_epochs":epochs,"patience":PATIENCE,"min_epochs":MIN_EPOCHS,"pilot_max_steps":16 if mode=="pilot" else None}
    t.save(run/"requested_config.json",cfg)
    weights=run/"weights";weights.mkdir()
    best=None;bestfile=None;actual=0
    optimizer.zero_grad(set_to_none=True)
    steps=len(dl);limit=min(16,steps) if mode=="pilot" else steps
    for ep in range(1,epochs+1):
        model.train()
        for mod in model.modules():
            if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm):mod.eval()
        loss_sum=0.;n=0
        for j,batch in enumerate(dl):
            if j>=limit:break
            x,y,_=t.unpack(batch,name)
            progress=ep-1+j/steps;warmup=3.
            factor=max(.01,min(1.,progress/warmup)) if progress<warmup else max(lrf,1-(progress-warmup)/max(epochs-warmup,1)*(1-lrf))
            for g in optimizer.param_groups:g["lr"]=g["base_lr"]*factor
            loss=t.loss_for(model,name,x,y)
            t.require(torch.isfinite(loss).item(),"Nonfinite custom loss")
            group_size=min(acc,limit-(j//acc)*acc)
            (loss/group_size).backward()
            if (j+1)%acc==0 or j+1==limit:
                torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
            loss_sum+=float(loss.detach());n+=1
            if ep==1 and (j+1)%200==0:print(f"{name} first epoch {j+1}/{steps} finite steps",flush=True)
        t.require(n==limit,"Incomplete training epoch")
        metrics=custom_metrics(model,name,vl)
        r={"epoch":ep,"train_batches":n,"train_loss":loss_sum/n,**metrics}
        t.require(all(math.isfinite(v) for v in r.values()),"Nonfinite epoch metrics")
        ck=weights/f"epoch{ep:03d}.pt"
        torch.save({"epoch":ep,"state":model.state_dict(),"config":config,"metrics":metrics,"model_name":name},ck)
        with (run/"results.csv").open("x" if ep==1 else "a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(r))
            if ep==1:w.writeheader()
            w.writerow(r)
        if best is None or metrics["map50"]>best["map50"]:best,bestfile=r,ck
        actual=ep
        print(f"{name} epoch {ep}/{epochs} loss={r['train_loss']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} mAP50={r['map50']:.4f} mAP50:95={r['map50_95']:.4f} best={best['epoch']}",flush=True)
        stop=mode=="full" and ep>=MIN_EPOCHS and ep-best["epoch"]>=PATIENCE
        if ep%10==0 or stop or ep==epochs:
            torch.save({"epoch":ep,"optimizer":optimizer.state_dict()},weights/f"optimizer_epoch{ep:03d}.pt")
        if stop:break
    t.require(best is not None,"No completed epoch")
    return {**save_selected(run,bestfile,best["epoch"]),**{k:best[k] for k in KEYS},
        "training_epochs":actual,"initial_sha256":t.sha(asset),"parameters":sum(p.numel() for p in model.parameters()),
        "batch":1,"backend":"transformers" if name=="detr" else "torchvision"}

def completed(name,mode):
    paths=list((OUT/mode/name).glob("*/completion.json"))
    t.require(len(paths)<=1,"Several successful runs; review before selecting")
    if not paths:return None
    r=t.js(paths[0])
    t.require(r["status"]=="PASSED" and r["source_sha256"]==t.sha(SCRIPT) and
             r["dataset_protocol_sha256"]==t.sha(DATA/"protocol.json") and
             t.sha(ROOT/r["checkpoint"])==r["sha256"],"Completed result changed")
    return r

def attempt(name,mode):
    import torch
    existing=completed(name,mode)
    if existing:print("SKIP completed",name,mode,flush=True);return existing
    pilot=completed(name,"pilot") if mode=="full" else None
    if mode=="full":t.require(pilot is not None,"Successful pilot required")
    run=OUT/mode/name/t.stamp();run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    t.seed();start=time.perf_counter()
    print("SSDD",mode.upper(),name,run,flush=True)
    try:
        result=native_train(run,name,mode) if name in NATIVE else custom_train(run,name,mode)
        if pilot:t.require(result["initial_sha256"]==pilot["initial_sha256"],"Pilot/full initial asset differs")
        result.update(status="PASSED",model=name,method=LABELS[name],mode=mode,
            training_status="EARLY_STOPPED" if mode=="full" and result["training_epochs"]<MAX_EPOCHS else "COMPLETED_BUDGET",
            planned_epochs=1 if mode=="pilot" else MAX_EPOCHS,
            source_sha256=t.sha(SCRIPT),dataset_protocol_sha256=t.sha(DATA/"protocol.json"),
            dataset_manifest_sha256=t.sha(DATA/"dataset_manifest.csv"),test_evaluated=False,
            seconds=time.perf_counter()-start)
        t.save(run/"completion.json",result);print(json.dumps(result,indent=2),flush=True);return result
    except BaseException as exc:
        t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise
    finally:
        gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pilot","full","all"),default="all",nargs="?")
    p.add_argument("--models",default="all",help="Comma-separated model IDs")
    a=p.parse_args()
    names=MODELS if a.models=="all" else tuple(a.models.split(","))
    t.require(set(names)<=set(MODELS) and len(names)==len(set(names)),"Unknown or repeated model")
    runtime=verify();OUT.mkdir(parents=True,exist_ok=True)
    # The original custom loader reads reference_config.json from its data
    # suite; keep a separate immutable copy of the shared hyperparameters.
    ref=DATA/"reference_config.json";cfg=reference_config()
    if ref.exists():t.require(t.js(ref)==cfg,"SSDD training hyperparameters changed")
    else:t.save(ref,cfg)
    campaign=OUT/"campaigns"/t.stamp();campaign.mkdir(parents=True)
    t.save(campaign/"protocol.json",{"runtime":runtime,"models":list(names),"mode":a.mode,
        "data_protocol_sha256":t.sha(DATA/"protocol.json"),"source_sha256":t.sha(SCRIPT),
        "reference_config_sha256":t.sha(ref),"max_epochs":MAX_EPOCHS,"patience":PATIENCE,"min_epochs":MIN_EPOCHS,
        "source_init":"Original COCO pretrained assets; no SSTD-trained weights","test_evaluated":False})
    errors=[];success=[]
    for name in names:
        try:
            if a.mode in ("pilot","all"):r=attempt(name,"pilot")
            if a.mode in ("full","all"):r=attempt(name,"full")
            success.append(r)
        except Exception as exc:
            print("MODEL FAILED (preserved, continuing):",name,repr(exc),flush=True)
            errors.append({"model":name,"error":repr(exc)})
    t.save(campaign/"summary.json",{"successful":success,"failures":errors,"test_evaluated":False})
    print("\nSSDD TABLE S1 VALIDATION-ONLY SUMMARY",flush=True)
    print("Model | Trained epochs | Selected epoch | P | R | F1 | mAP50 | mAP50:95",flush=True)
    for r in success:print(r["model"],r["training_epochs"],r["selected_epoch"],*[f"{100*r[k]:.2f}" for k in KEYS],flush=True)
    for r in errors:print("FAILED:",r,flush=True)
    print("RESULTS:",campaign,flush=True)
    print("NO HELD-OUT TEST EVALUATION. S2-ShipNet requires a separate SSDD-only two-stage run.",flush=True)

if __name__=="__main__":main()
