#!/usr/bin/env python3
"""SSDD-only S²-ShipNet: exact original SGTAM/SAME, E2 teacher, SGPLG, E3.

No SSTD-trained weights, no synthetic ship insertion, and no test inference.
Stage1: 100 epochs for SSDD. Teacher and E3: max100, validation AP50 early stop.
Original 300-epoch SSTD source, checkpoints and results are unchanged.
SGPLG: original saliency/photometric-view code and training-pool quality gate.
All artifacts are separate from the SSTD and SSDD comparison campaigns.
"""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,math,random,shutil,time,traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import run_s2shipnet_table2_v1 as t
import run_s2shipnet_ssdd_comparison_v1 as comparison

ROOT=t.ROOT
DATA=comparison.DATA
OUT=DATA/"proposed_v2_100epochs"
SCRIPT=Path(__file__).resolve()
STAGES=("stage1","teacher","sgplg","final")
SEED=42
VIEWS=256
CALIBRATION=64
STAGE1_EPOCHS=100
MAX_EPOCHS=100
MIN_EPOCHS=20
PATIENCE=15

def hash_package(path):
    h=hashlib.sha256()
    for p in sorted(list(path.rglob("*.py"))+list(path.rglob("*.json"))):
        h.update(p.relative_to(path).as_posix().encode());h.update(p.read_bytes())
    return h.hexdigest()

def dependencies():
    names=("s2shipnet_stage1_architecture_v2","s2shipnet_stage2_v1","s2shipnet_stage2_e1_v1","s2shipnet_stage2_e2_v1")
    out={n:hash_package(ROOT/n) for n in names}
    for n in names:t.require((ROOT/n).is_dir(),"Missing original implementation: "+n)
    for n in ("run_s2shipnet_e3_sgplg_v2.py","run_s2shipnet_ssdd_comparison_v1.py","run_s2shipnet_table2_v1.py"):
        out[n]=t.sha(ROOT/n)
    return out

def current_protocol():
    return {"source_sha256":t.sha(SCRIPT),"dataset_protocol_sha256":t.sha(DATA/"protocol.json"),
        "dataset_manifest_sha256":t.sha(DATA/"dataset_manifest.csv"),"dependencies":dependencies(),
        "runtime":t.verify_runtime(),"stage1_epochs":STAGE1_EPOCHS,"detector_max_epochs":MAX_EPOCHS,
        "minimum_detector_epochs":MIN_EPOCHS,"patience":PATIENCE,"seed":SEED,
        "pretraining_pool":"800 real SSDD training images; no labels, no synthetic ship injection",
        "teacher_pool":"800 manually annotated SSDD training images",
        "pseudo_pool":"256 distinct SSDD training-parent photometric views, 64 calibration/192 diagnostic",
        "final_pool":"800 manual train images plus quality-approved diagnostic pseudo-label views",
        "selection":"Highest SSDD validation mAP50 for teacher and final; complete 100-epoch SSDD Stage1 export",
        "test_evaluation_performed":False,"sstd_trained_weights_used":False}

def new_campaign():
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    t.save(run/"protocol.json",current_protocol())
    (run/"original_source").mkdir()
    for n in dependencies():
        p=ROOT/n
        dst=run/"original_source"/n
        if p.is_dir():shutil.copytree(p,dst,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        else:shutil.copy2(p,dst)
    return run

def completed(campaign,stage):
    paths=list((campaign/stage).glob("*/completion.json"))
    t.require(len(paths)<=1,"Multiple successful stages, inspect campaign")
    if not paths:return None
    r=t.js(paths[0])
    t.require(r["status"]=="PASSED" and r["campaign_protocol_sha256"]==t.sha(campaign/"protocol.json"),"Stage provenance differs")
    if "checkpoint" in r:t.require(t.sha(ROOT/r["checkpoint"])==r["sha256"],"Stage checkpoint changed")
    if "encoder" in r:t.require(t.sha(ROOT/r["encoder"])==r["encoder_sha256"],"Encoder changed")
    if "manifest" in r:t.require(t.sha(ROOT/r["manifest"])==r["manifest_sha256"],"Pseudo-label manifest changed")
    return r

def train_rows():
    rows=[r for r in t.rows(DATA/"dataset_manifest.csv") if r["split"]=="train"]
    t.require(len(rows)==800,"Wrong train count")
    return rows

def stage1(campaign,run):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader
    from s2shipnet_stage1_architecture_v2.scripts.common import DEFAULT_CONFIG,read_config
    from s2shipnet_stage1_architecture_v2.scripts.data import Stage1Dataset
    from s2shipnet_stage1_architecture_v2.scripts.train_stage1 import rng_state,atomic_save
    from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import S2ShipNetStage1
    doc,cfg=read_config(DEFAULT_CONFIG);train=doc["training"]
    t.require(train["epochs"]==300 and train["batch_size"]==1,"Original Stage1 schedule changed")
    # Validate the locked source configuration before making a campaign-local copy.
    # Only the SSDD pretraining epoch budget changes; the SSTD config stays intact.
    train["epochs"]=STAGE1_EPOCHS
    t.save(run/"stage1_config.json",doc)
    records=[]
    for r in train_rows():
        p=DATA/r["image"]
        t.require(p.parent==DATA/"dataset/train/images" and t.sha(p)==r["image_sha256"],"Wrong Stage1 input")
        with Image.open(p) as im: mode=im.mode
        records.append({"path":p,"width":int(r["width"]),"height":int(r["height"]),"mode":mode,"record_id":p.stem,"source_type":"real"})
    dataset=Stage1Dataset(records,cfg.image_size)
    t.csvout(run/"pretraining_manifest.csv",[{"image":str(r["path"].relative_to(ROOT)),"sha256":t.sha(r["path"]),"record_id":r["record_id"]} for r in records])
    fingerprints={"config_sha256":t.sha(run/"stage1_config.json"),
        "original_config_sha256":t.sha(DEFAULT_CONFIG),"dataset_manifest_sha256":t.sha(DATA/"dataset_manifest.csv"),
        "campaign_protocol_sha256":t.sha(campaign/"protocol.json"),"pretraining_manifest_sha256":t.sha(run/"pretraining_manifest.csv")}
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=S2ShipNetStage1(cfg).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=train["learning_rate"],weight_decay=train["weight_decay"])
    (run/"checkpoints").mkdir()
    with (run/"steps.csv").open("x",newline="") as sf,(run/"epochs.csv").open("x",newline="") as ef:
        sw=csv.writer(sf);ew=csv.writer(ef)
        sw.writerow(["epoch","step","record_id","loss"]);ew.writerow(["epoch","steps","mean_masked_mse","seconds","peak_cuda_mib"])
        for ep in range(1,STAGE1_EPOCHS+1):
            model.train();start=time.perf_counter();total=0.;n=0
            generator=torch.Generator().manual_seed(SEED+ep)
            dl=DataLoader(dataset,batch_size=1,shuffle=True,generator=generator,num_workers=train["num_workers"],pin_memory=True)
            torch.cuda.reset_peak_memory_stats()
            for step,(x,rid) in enumerate(dl,1):
                x=x.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
                loss=model(x)["loss"]
                t.require(torch.isfinite(loss).item(),f"Nonfinite Stage1 loss {ep}/{step}")
                loss.backward()
                for key,p in model.named_parameters():
                    t.require(p.grad is not None and torch.isfinite(p.grad).all().item(),f"Invalid gradient {key} at {ep}/{step}")
                optimizer.step()
                v=float(loss.detach());total+=v;n+=1
                sw.writerow([ep,step,rid[0],f"{v:.10g}"]);sf.flush()
                if step==1 or step%100==0:print(f"SSDD Stage1 epoch {ep}/{STAGE1_EPOCHS} step {step}/800 loss {v:.6f}",flush=True)
            t.require(n==800,"Incomplete Stage1 epoch")
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            ew.writerow([ep,n,total/n,elapsed,torch.cuda.max_memory_allocated()/2**20]);ef.flush()
            atomic_save({"kind":"full","epoch":ep,"fingerprints":fingerprints,"config":doc,
                         "model":model.state_dict(),"optimizer":optimizer.state_dict(),"rng":rng_state()},
                        run/"checkpoints"/f"epoch_{ep:03d}.pt")
            print(f"SSDD Stage1 epoch {ep}/{STAGE1_EPOCHS} MSE={total/n:.6f} seconds={elapsed:.1f}",flush=True)
    encoder={k:v.detach().cpu() for k,v in model.state_dict().items() if k.startswith(("patch_embed.","same.")) or k=="position"}
    dest=run/"encoder_final.pt"
    atomic_save({"kind":"full","epoch":STAGE1_EPOCHS,"config":asdict(cfg),"fingerprints":fingerprints,"encoder":encoder},dest)
    return {"encoder":str(dest.relative_to(ROOT)),"encoder_sha256":t.sha(dest),"epochs":STAGE1_EPOCHS,
            "last_mean_masked_mse":total/n,"images":800,"labels_used_for_pretraining":False}

def export_for(campaign):
    import torch
    r=completed(campaign,"stage1");t.require(r is not None,"Complete Stage1 first")
    export=torch.load(ROOT/r["encoder"],map_location="cpu",weights_only=True)
    fp=export["fingerprints"]
    t.require(export["kind"]=="full" and export["epoch"]==STAGE1_EPOCHS and
              r["epochs"]==STAGE1_EPOCHS and
              fp["campaign_protocol_sha256"]==t.sha(campaign/"protocol.json") and
              fp["dataset_manifest_sha256"]==t.sha(DATA/"dataset_manifest.csv") and
              fp["config_sha256"]==t.sha((ROOT/r["encoder"]).parent/"stage1_config.json"),
              "Wrong SSL encoder provenance")
    return export,r["encoder_sha256"]

def load_ssdd_encoder(export):
    """Load the original TransferredSAME class, with the actual SSDD budget.
    The original SSTD from_export method continues to require epoch 300.
    No epoch metadata is rewritten, and no original source file is patched.
    """
    import torch
    from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import Stage1Config
    from s2shipnet_stage2_v1.models.encoder import TransferredSAME
    t.require(export.get("kind")=="full" and export.get("epoch")==STAGE1_EPOCHS,
              "Expected a completed 100-epoch SSDD encoder export")
    state=export["encoder"]
    t.require(state and all(torch.isfinite(v).all().item() for v in state.values()),
              "Nonfinite SSDD encoder weights")
    model=TransferredSAME(Stage1Config(**export["config"]))
    model.load_state_dict(state,strict=True)
    actual=model.state_dict()
    t.require(set(actual)==set(state) and
              all(actual[k].dtype==torch.float32 and
                  torch.equal(actual[k].detach().cpu(),state[k]) for k in actual),
              "SSDD encoder transfer differs from export")
    return model

def install_ssdd_encoder(model,export):
    """Reuse the original E1 installation and feature fusion with an SSDD loader.
    Only the in-process module reference is scoped to this call. Checkpoint model
    classes and their permanent module paths are unchanged.
    """
    from types import SimpleNamespace
    from unittest.mock import patch
    import s2shipnet_stage2_e1_v1.models.e1 as e1_arch
    from s2shipnet_stage2_v1.models.encoder import TransferredSAME
    t.require(e1_arch.TransferredSAME is TransferredSAME,
              "Unexpected original E1 encoder reference")
    with patch.object(e1_arch,"TransferredSAME",SimpleNamespace(from_export=load_ssdd_encoder)):
        model.install_same(export)
    t.require(type(model.same_encoder) is TransferredSAME,
              "Original transferred encoder class was not preserved")

def detector_config():
    p=ROOT/"results/stage2_e2_v1/full/20261226T033031021745Z_0e98b88f/requested_config.json"
    cfg=t.js(p)
    t.require(cfg["imgsz"]==1024 and cfg["optimizer"]=="AdamW" and cfg["lr0"]==.001 and cfg["batch"]==4,"Original E2 config changed")
    cfg.update(epochs=MAX_EPOCHS,patience=0,batch=4,save_period=1,device=0,resume=False,val=True,split="val",exist_ok=False)
    for k in ("trainer","data","project","name","model","cfg"):cfg.pop(k,None)
    return cfg

def original_weights():
    model,asset=comparison.frozen_native("yolov12n")
    return model,asset

def make_final_dataset(campaign,run):
    import yaml
    pseudo=completed(campaign,"sgplg");t.require(pseudo is not None,"SGPLG quality gate must pass first")
    t.require(pseudo["teacher_sha256"]==completed(campaign,"teacher")["sha256"],"Pseudo teacher differs")
    approved=t.rows(ROOT/pseudo["manifest"])
    t.require(approved,"No released pseudo-labels")
    overlay=run/"dataset"
    manifest=[]
    for split in ("train","val"):
        (overlay/split/"images").mkdir(parents=True);(overlay/split/"labels").mkdir()
    train_hashes={r["image_sha256"] for r in train_rows()}
    for r in t.rows(DATA/"dataset_manifest.csv"):
        s=r["split"]
        if s not in ("train","val"):continue
        src=DATA/r["image"];lbl=DATA/r["label"]
        dst=overlay/s/"images"/src.name; lab=overlay/s/"labels"/lbl.name
        t.copy(src,dst,r["image_sha256"]);t.copy(lbl,lab,r["label_sha256"])
        manifest.append(dict(split=s,supervision="manual",image=str(dst),label=str(lab),
            image_sha256=r["image_sha256"],label_sha256=r["label_sha256"],boxes=int(r["instances"])))
    pseudo_hashes=set()
    for r in approved:
        t.require(r["parent_sha256"] in train_hashes,"Pseudo view parent not in SSDD training pool")
        src=ROOT/r["image"];lbl=ROOT/r["label"]
        t.require(r["image_sha256"] not in pseudo_hashes,"Repeated pseudo view")
        pseudo_hashes.add(r["image_sha256"])
        dst=overlay/"train/images"/src.name;lab=overlay/"train/labels"/lbl.name
        t.copy(src,dst,r["image_sha256"]);t.copy(lbl,lab,r["label_sha256"])
        manifest.append(dict(split="train",supervision="sgplg",image=str(dst),label=str(lab),
            image_sha256=r["image_sha256"],label_sha256=r["label_sha256"],boxes=int(r["num_pseudo_boxes"])))
    t.csvout(run/"final_dataset_manifest.csv",manifest)
    with (run/"data_train.yaml").open("x") as f:
        yaml.safe_dump({"path":str(overlay),"train":"train/images","val":"val/images","nc":1,"names":{0:"ship"}},f,sort_keys=False)
    return overlay,run/"data_train.yaml",manifest

def detector(campaign,run,final):
    import torch
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    from s2shipnet_stage2_e2_v1.scripts.trainer import E2Trainer
    from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
    export,encoder_sha=export_for(campaign)
    # Keep the original native YOLO-weight transfer and E2 installation
    # order. Only replace the hard-coded SSTD export with our SSDD export.
    class SSDDE2Trainer(E2Trainer):
        def get_model(self,cfg=None,weights=None,verbose=True):
            t.require(weights is not None,"COCO initial YOLOv12n required")
            model=self.set_model_names_for_load(E2DetectionModel(cfg,nc=self.data["nc"],ch=self.data.get("channels",3),verbose=verbose))
            model.load(weights)
            source,target=weights.state_dict(),model.state_dict()
            matched=[k for k in source if k in target and source[k].shape==target[k].shape]
            t.require(len(matched)==685 and all(torch.equal(source[k].detach().cpu(),target[k].detach().cpu()) for k in matched),"YOLO tensor transfer mismatch")
            install_ssdd_encoder(model,export);assert_encoder_exact(model,export)
            model.install_ssa(initial_mix=.02);model.e2_matched_yolo_tensors=len(matched)
            return model
    if final:
        overlay,datayaml,manifest=make_final_dataset(campaign,run)
    else:
        overlay=DATA/"dataset";datayaml=DATA/"data_train.yaml"
        manifest=[dict(split=r["split"],supervision="manual",image=str(DATA/r["image"]),label=str(DATA/r["label"]),boxes=int(r["instances"]))
                  for r in t.rows(DATA/"dataset_manifest.csv") if r["split"] in ("train","val")]
    train_count=sum(r["split"]=="train" for r in manifest)
    pseudo_count=sum(r["supervision"]=="sgplg" for r in manifest)
    cfg=detector_config();t.save(run/"requested_config.json",cfg)
    t.seed();model,asset=original_weights()
    check={};state={"best":-1.,"epoch":0,"seen":0}
    expected_train={Path(r["image"]).resolve() for r in manifest if r["split"]=="train"}
    expected_val={Path(r["image"]).resolve() for r in manifest if r["split"]=="val"}
    def on_start(tr):
        m=tr.model
        t.require(type(m) is E2DetectionModel and next(m.parameters()).is_cuda,"Wrong model or device")
        assert_encoder_exact(m,export)
        t.require(sum(p.numel() for p in m.parameters())==4918204 and m.e2_matched_yolo_tensors==685,"Original architecture count changed")
        ids={id(p) for g in tr.optimizer.param_groups for p in g["params"]}
        for prefix in ("same_encoder.","same_fusions.","ssa_blocks."):
            branch=[p for n,p in m.named_parameters() if n.startswith(prefix)]
            t.require(branch and all(p.requires_grad and id(p) in ids for p in branch),"Missing trainable branch "+prefix)
        mixes=[b.mix_logit.sigmoid().detach().item() for b in m.ssa_blocks]
        t.require(len(mixes)==3 and all(abs(v-.02)<1e-5 for v in mixes),"SSA initialization differs")
        ds=tr.train_loader.dataset
        t.require({Path(p).resolve() for p in ds.im_files}==expected_train and
                  {Path(p).resolve() for p in tr.test_loader.dataset.im_files}==expected_val,"Loader mismatch")
        loaded={str(Path(r["im_file"]).resolve()):len(r["cls"]) for r in ds.labels}
        for r in manifest:
            if r["supervision"]=="sgplg":
                t.require(loaded.get(str(Path(r["image"]).resolve()))==r["boxes"],"Pseudo label count mismatch")
        check.update({"train":train_count,"val":len(expected_val),"pseudo":pseudo_count,"parameters":4918204,"ssa_initial":mixes})
        t.save(run/"loader_optimizer_check.json",check)
    def on_epoch(tr):
        ep=int(tr.epoch)+1
        if ep<=state["seen"]:return
        state["seen"]=ep;ap=float(tr.metrics["metrics/mAP50(B)"])
        t.require(math.isfinite(ap),"Nonfinite validation AP")
        if ap>state["best"]:state.update(best=ap,epoch=ep)
        if ep>=MIN_EPOCHS and ep-state["epoch"]>=PATIENCE:
            tr.stop=True;print(f"EARLY STOP: epoch {ep} best {state['epoch']} AP50={state['best']:.5f}",flush=True)
    model.add_callback("on_train_start",on_start);model.add_callback("on_fit_epoch_end",on_epoch)
    model.train(trainer=SSDDE2Trainer,data=str(datayaml),project=str(run),name="training",**cfg)
    t.require(check.get("train")==train_count and check.get("val")==116,"Loader check missing")
    tr=run/"training";rows=t.rows(tr/"results.csv");actual=len(rows)
    t.require(1<=actual<=MAX_EPOCHS and [int(float(r["epoch"])) for r in rows]==list(range(1,actual+1)),"Invalid epoch history")
    for r in rows:t.metric_row(r)
    best=max(rows,key=lambda r:float(r["metrics/mAP50(B)"]));ep=int(float(best["epoch"]))
    t.require(actual==MAX_EPOCHS or (actual>=MIN_EPOCHS and actual-ep>=PATIENCE),"Unexpected detector termination")
    ckpath=tr/"weights"/f"epoch{ep-1}.pt"
    ck=torch.load(ckpath,map_location="cpu",weights_only=False)
    saved=ck.get("ema")
    if saved is None:saved=ck.get("model")
    t.require(ck["epoch"]==ep-1 and type(saved) is E2DetectionModel,"Wrong checkpoint")
    t.require(all(not v.is_floating_point() or torch.isfinite(v).all().item() for v in saved.state_dict().values()),"Nonfinite checkpoint")
    ssa_mix=[float(b.mix_logit.sigmoid()) for b in saved.ssa_blocks]
    del ck,saved
    return {**comparison.save_selected(run,ckpath,ep),**t.metric_row(best),"training_epochs":actual,"planned_epochs":MAX_EPOCHS,
            "encoder_sha256":encoder_sha,"initial_sha256":t.sha(asset),"train_images":train_count,"manual_images":800,
            "pseudo_images":pseudo_count,"selected_ssa_mix":ssa_mix,"backend":"ultralytics",
            "model":"s2shipnet" if final else "ssdd_e2_teacher","method":"S²-ShipNet E3" if final else "YOLOv12n+SAME+SSA teacher"}

def sgplg(campaign,run):
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    import run_s2shipnet_e3_sgplg_v2 as s
    export,encoder_sha=export_for(campaign)
    teacher_record=completed(campaign,"teacher");t.require(teacher_record is not None,"Complete SSDD teacher first")
    teacher=YOLO(str(ROOT/teacher_record["checkpoint"]))
    t.require(type(teacher.model) is E2DetectionModel and teacher_record["encoder_sha256"]==encoder_sha,"Teacher provenance mismatch")
    encoder=load_ssdd_encoder(export).cuda().float().eval()
    rows=t.rows(DATA/"dataset_manifest.csv")
    forbidden={r["pixel_sha256"] for r in rows}
    # Distinct content, not just filenames, for calibration/diagnostic parents.
    unique={}
    for r in train_rows():unique.setdefault(r["pixel_sha256"],r)
    keys=sorted(unique);rng=np.random.default_rng(SEED)
    order=rng.permutation(len(keys))
    views=run/"views/images";views.mkdir(parents=True)
    items=[];used=set(forbidden)
    for index in order:
        if len(items)==VIEWS:break
        r=unique[keys[int(index)]];p=DATA/r["image"]
        i=len(items)
        view,transform=s.make_view(p,np.random.default_rng(np.random.SeedSequence([SEED,int(index),773])))
        h,w=view.shape
        pixel=hashlib.sha256(str((w,h)).encode()+view.tobytes()).hexdigest()
        if pixel in used:continue
        used.add(pixel)
        dst=views/f"ssdd_e3_view_{i+1:04d}.png"
        with dst.open("xb") as f:Image.fromarray(view).save(f,format="PNG")
        saliency,mask,n=s.saliency_and_regions(encoder,view)
        candidates=s.teacher_candidates(teacher,view,saliency,mask)
        items.append({"id":dst.stem,"partition":"calibration" if i<CALIBRATION else "diagnostic",
            "parent_path":str(p.relative_to(ROOT)),"parent_label":str((DATA/r["label"]).relative_to(ROOT)),
            "parent_sha256":r["image_sha256"],"parent_label_sha256":r["label_sha256"],
            "view_path":str(dst.relative_to(ROOT)),"view_sha256":t.sha(dst),"view_pixel_sha256":pixel,
            "transform":transform,"region_components":n,"candidates":candidates})
        if (i+1)%16==0:print(f"SSDD SGPLG {i+1}/{VIEWS}, candidates {len(candidates)}",flush=True)
    t.require(len(items)==VIEWS,"Insufficient distinct pseudo views")
    # Candidates are fixed before opening the training GT for threshold
    # calibration and diagnostic assessment (neither is independent test data).
    t.save(run/"generation_manifest.json",items)
    truths={}
    for item in items:
        p=ROOT/item["parent_label"];t.require(t.sha(p)==item["parent_label_sha256"],"Parent label changed")
        truths[item["id"]]=s.load_parent_gt(p)
    cal=[r for r in items if r["partition"]=="calibration"]
    diag=[r for r in items if r["partition"]=="diagnostic"]
    grid=[s.evaluate_profile(cal,truths,c,u) for c in s.CONFIDENCES for u in s.SUPPORTS]
    choice=s.select(grid)
    diagnostic=s.evaluate_profile(diag,truths,choice["teacher_confidence"],choice["min_region_support"])
    teacher_at_same=s.evaluate_profile(diag,truths,choice["teacher_confidence"],0,True)
    passed=s.passes(choice) and s.passes(diagnostic)
    report={"status":"PASSED" if passed else "FAILED_QUALITY_GATE","selected_calibration":choice,
            "selected_diagnostic":diagnostic,"teacher_only_same_confidence_diagnostic":teacher_at_same,
            "all_calibration_profiles":grid,"precision_min":s.MIN_PRECISION,"recall_min":s.MIN_RECALL,
            "teacher_sha256":teacher_record["sha256"],"encoder_sha256":encoder_sha,
            "train_pool_diagnostic_only":True,"test_evaluated":False}
    t.save(run/"quality_report.json",report)
    print("SGPLG quality gate:",report["status"],json.dumps(diagnostic),flush=True)
    t.require(passed,"SGPLG quality gate failed. No E3 training or pseudo-label release.")
    label_dir=run/"pseudo_labels";label_dir.mkdir()
    approved=[]
    for item in diag:
        pred=s.filtered(item,choice["teacher_confidence"],choice["min_region_support"])
        if not pred:continue
        p=label_dir/(item["id"]+".txt")
        with p.open("x") as f:
            for x in pred:
                x1,y1,x2,y2=x["xyxy"];f.write(f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}\n")
        approved.append({"image":item["view_path"],"label":str(p.relative_to(ROOT)),
            "image_sha256":item["view_sha256"],"label_sha256":t.sha(p),"parent_sha256":item["parent_sha256"],
            "num_pseudo_boxes":len(pred)})
    t.require(approved,"No approved pseudo views")
    dest=run/"approved_pseudo_manifest.csv";t.csvout(dest,approved)
    return {"manifest":str(dest.relative_to(ROOT)),"manifest_sha256":t.sha(dest),
            "teacher_sha256":teacher_record["sha256"],"encoder_sha256":encoder_sha,
            "released_views":len(approved),"released_boxes":sum(x["num_pseudo_boxes"] for x in approved),
            "diagnostic":diagnostic,"quality_report":str((run/"quality_report.json").relative_to(ROOT))}

def attempt(campaign,stage):
    import torch
    already=completed(campaign,stage)
    if already:print("SKIP completed:",stage,flush=True);return already
    idx=STAGES.index(stage)
    for prereq in STAGES[:idx]:t.require(completed(campaign,prereq) is not None,"Missing "+prereq)
    run=campaign/stage/t.stamp();run.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();print("SSDD PROPOSED",stage.upper(),run,flush=True)
    try:
        if stage=="stage1":r=stage1(campaign,run)
        elif stage=="teacher":r=detector(campaign,run,False)
        elif stage=="sgplg":r=sgplg(campaign,run)
        else:r=detector(campaign,run,True)
        r.update(status="PASSED",stage=stage,campaign_protocol_sha256=t.sha(campaign/"protocol.json"),
                 test_evaluated=False,seconds=time.perf_counter()-start)
        t.save(run/"completion.json",r);print(json.dumps(r,indent=2),flush=True);return r
    except BaseException as exc:
        t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise
    finally:gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("all",)+STAGES,default="all",nargs="?")
    p.add_argument("--run",type=Path,help="Existing campaign; skips completed stages and preserves all attempts")
    a=p.parse_args()
    comparison.verify()
    if a.run:
        campaign=a.run.resolve()
        t.require(campaign.parent==OUT.resolve() and t.js(campaign/"protocol.json")==current_protocol(),"Campaign provenance changed")
    else:
        t.require(a.mode in ("all","stage1"),"Pass --run from a completed Stage1 campaign")
        campaign=new_campaign()
    print("SSDD PROPOSED CAMPAIGN:",campaign,flush=True)
    for stage in STAGES if a.mode=="all" else (a.mode,):attempt(campaign,stage)
    print("RESULTS:",campaign,flush=True)
    print("NO HELD-OUT TEST INFERENCE.",flush=True)

if __name__=="__main__":main()
