#!/usr/bin/env python3
"""SAR-NanoShipNet figure-based reimplementation for SSTD Table 2.
Authors: Zhang et al., ISPRS JPRS 232 (2026), 262-279, Fig.4.
Original module sources are loaded from the user's pinned author repository.
No author code is embedded or redistributed here. Exact unpublished architecture
and weights are unavailable; this is explicitly a reimplementation, not an
official reproduction. Train/validation only; never accesses the test subset.
"""
from __future__ import annotations
import argparse, copy, csv, gc, hashlib, importlib.util, json, math, shutil, subprocess, sys, time, traceback
from pathlib import Path
import run_s2shipnet_table2_v1 as t
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer

SUITE=t.ROOT/"results/table2_comparison_v1/20261226T220047163471Z_ab954ed2"
REPO=t.ROOT/"external_models/SAR-NanoShipNet"
OUT=SUITE/"sar_nano_reimplementation_v1"
COMMIT="b60291e40fa5902f5064f50d7153a5749a52b018"
SOURCE_HASHES={
 "DABConv.py":"b6cb68603a2c81812c158f215bfcbd392f4dc6c0fcbd5412948d77556bd6b822",
 "VCSPPF.py":"6cd153807a00bfa02e9b56df59ddd80a46e2f5cbdf29af6b46e151ac95730159",
 "D-CLEM.py":"09991557171f8badc6eaa81db23b4e296965140c2f39aa7a3d831d970b804426",
 "README.md":"dccd7023155675328fa7a5d3d82e00caf668299f35ad9a04986fb65450e5867c",
}
SCRIPT=Path(__file__).resolve()
DAB_INDICES=(0,1,3,5,7)
REPLACED=set(DAB_INDICES)|{2,9,22}
MODEL_NAME="sar_nanoshipnet_fig4_reimplementation"
ASSUMPTIONS={
 "reference":"Zhang et al., doi:10.1016/j.isprsjprs.2025.12.006, Fig.4",
 "status":"figure-based reimplementation, not authors' complete unpublished configuration",
 "backbone":"YOLOv8n channel widths and C2f repeats from frozen COCO asset; swap five backbone Conv layers for original DABConv; first C2f replaced by D-CLEM; final SPPF replaced by VCSPPF",
 "neck":"YOLOv8n PAN topology; Fig.4 shows two output heads, interpreted as stride16/P4 and stride32/P5. P3 is used for neck fusion, not direct prediction.",
 "dclem":"Fig.4 depicts sequential stem with no explicit previous-layer edge. Use author module x_prev=None, no inferred extra projection.",
 "unspecified":"Exact channel widths/repeat counts/deform_groups and complete config not publicly specified; keep authors' module defaults. Measured parameter count may differ from the paper's 11.8M.",
 "init":"Frozen COCO YOLOv8n weights for unchanged graph layers only; original modules and two-scale detection head initialized fresh.",
 "training":"Common SSTD 1604 labeled train (676 real+928 synthetic) and 149 real validation, 1024 pixels; AdamW, FP32, batch 1, validation mAP50 patience15/min20/max100. Not original paper's 800px, batch16, 200 epochs.",
 "label":"SAR-NanoShipNet (Fig.4 reimplementation)"
}

def author_modules():
    """Pin source bytes; make dynamically imported classes available to pickle."""
    for fn,digest in SOURCE_HASHES.items():
        t.require(t.sha(REPO/fn)==digest,"Author module file differs: "+fn)
    modules=[]
    for filename,modname,classname in (
        ("DABConv.py","s2shipnet_author_nano_dabconv_v1","DABConv"),
        ("VCSPPF.py","s2shipnet_author_nano_vcsppf_v1","VCSPPF"),
        ("D-CLEM.py","s2shipnet_author_nano_dclem_v1","D_CLEM"),
    ):
        if modname not in sys.modules:
            spec=importlib.util.spec_from_file_location(modname,REPO/filename)
            mod=importlib.util.module_from_spec(spec);sys.modules[modname]=mod
            spec.loader.exec_module(mod)
        modules.append(getattr(sys.modules[modname],classname))
    return modules
# Register on import as well, so official module types resolve when checkpoints
# from this reimplementation are loaded (run from the canonical project root).
DABConv,VCSPPF,D_CLEM=author_modules()

def graph_metadata(new,old):
    new.i=old.i;new.f=old.f
    new.type=type(new).__module__+"."+type(new).__name__
    new.np=sum(p.numel() for p in new.parameters())
    return new

def state_digest(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():
        h.update(key.encode()+b"\0")
        h.update(str(value.dtype).encode()+b"\0"+str(tuple(value.shape)).encode()+b"\0")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def clone_cfg(weights):
    cfg=copy.deepcopy(weights.yaml)
    t.require(len(cfg["backbone"])==10 and len(cfg["head"])==13,"Unexpected YOLOv8n graph")
    t.require(cfg["head"][-1][0]==[15,18,21],"Unexpected YOLOv8 detection routes")
    cfg["nc"]=1
    cfg["head"][-1][0]=[18,21]
    cfg["head"][-1][3]=[1]
    return cfg

class NanoFig4Model(DetectionModel):
    """The published Fig.4 topology with explicit YOLOv8n width assumptions."""
    def __init__(self,cfg,weights,ch=3,verbose=True):
        super().__init__(cfg=cfg,ch=ch,nc=1,verbose=verbose)
        t.require(len(self.model)==23,"Unexpected base graph size")
        t.require(list(self.stride.int().tolist())==[16,32],"Expected P4/P5 heads")
        # Copy only unchanged layers from the frozen pretrained base. No
        # accidental transfer from three-scale to the new two-scale head.
        src=weights.state_dict()
        matching={}
        for k,v in self.state_dict().items():
            parts=k.split(".")
            if len(parts)>1 and parts[0]=="model" and parts[1].isdigit() and int(parts[1]) not in REPLACED:
                if k in src and src[k].shape==v.shape:matching[k]=src[k]
        t.require(len(matching)>0,"No matching pretrained unchanged layers")
        self.load_state_dict(matching,strict=False)
        topology=[]
        for i in DAB_INDICES:
            old=self.model[i];conv=old.conv
            t.require(conv.kernel_size==(3,3) and conv.stride==(2,2) and conv.groups==1,"Unexpected stem/downsampling Conv")
            new=DABConv(conv.in_channels,conv.out_channels,kernel_size=3,stride=2,padding=1)
            self.model[i]=graph_metadata(new,old)
            topology.append((i,"DABConv",conv.in_channels,conv.out_channels,2))
        old=self.model[2];cin=old.cv1.conv.in_channels;cout=old.cv2.conv.out_channels
        t.require(cin==cout and cin%4==0,"Unexpected D-CLEM channels")
        self.model[2]=graph_metadata(D_CLEM(cin,cout),old)
        topology.append((2,"D-CLEM",cin,cout,1))
        old=self.model[9];cin=old.cv1.conv.in_channels;cout=old.cv2.conv.out_channels
        self.model[9]=graph_metadata(VCSPPF(cin,cout),old)
        topology.append((9,"VC-SPPF",cin,cout,1))
        self.nano_topology=sorted(topology)
        self.transferred_keys=sorted(matching)
        self.nano_assumptions=ASSUMPTIONS

class NanoTrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        t.require(weights is not None,"Use frozen original COCO YOLOv8n initialization")
        model=NanoFig4Model(clone_cfg(weights),weights,ch=3,verbose=verbose)
        return model

def verify_sources():
    t.verify(SUITE)
    h=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()
    t.require(h==COMMIT,"Author repository commit changed")
    author_modules()
    asset=SUITE/"initial_assets/yolov8n/yolov8n.pt"
    pilot=t.completed(SUITE,"pilot","yolov8n")
    t.require(pilot is not None and t.sha(asset)==pilot["initial_sha256"],"Frozen YOLOv8n initial asset mismatch")
    return asset

def completed(mode):
    paths=list((OUT/mode).glob("*/completion.json"))
    t.require(len(paths)<=1,"Multiple successful trials; inspect before choosing")
    if not paths:return None
    r=t.js(paths[0])
    t.require(r["source_sha256"]==t.sha(SCRIPT) and t.sha(t.ROOT/r["checkpoint"])==r["sha256"],"Completed artifact changed")
    return r

def smoke(asset):
    run=OUT/"smoke"/t.stamp();run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    t.seed()
    weights=YOLO(str(asset)).model
    m=NanoFig4Model(clone_cfg(weights),weights,verbose=False).cuda()
    m.train()
    x=torch.rand(1,3,128,128,device="cuda")
    features={}
    hooks=[]
    for idx in (0,1,2,3,5,7,9,15,18,21):
        hooks.append(m.model[idx].register_forward_hook(lambda mod,inp,out,i=idx:features.__setitem__(str(i),list(out.shape))))
    pred=m(x)
    for h in hooks:h.remove()
    # Detect outputs in current Ultralytics may be nested dict/list tensors.
    def tensors(v):
        if torch.is_tensor(v):yield v
        elif isinstance(v,dict):
            for z in v.values():yield from tensors(z)
        elif isinstance(v,(tuple,list)):
            for z in v:yield from tensors(z)
    ts=list(tensors(pred))
    t.require(ts and all(torch.isfinite(v).all().item() for v in ts),"Nonfinite smoke output")
    loss=sum(v.float().square().mean() for v in ts if v.requires_grad)
    t.require(torch.is_tensor(loss),"No differentiable output")
    loss.backward()
    t.require(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in m.parameters()),"Nonfinite gradient")
    for idx in DAB_INDICES+(2,9):
        t.require(any(p.grad is not None for p in m.model[idx].parameters()),"Module receives no gradient")
    r={"status":"PASSED","model":MODEL_NAME,"author_commit":COMMIT,
       "module_sha256":SOURCE_HASHES,"initial_asset_sha256":t.sha(asset),
       "source_sha256":t.sha(SCRIPT),"parameters":sum(p.numel() for p in m.parameters()),
       "head_strides":m.stride.int().tolist(),"feature_shapes_128":features,
       "topology":m.nano_topology,"assumptions":ASSUMPTIONS,
       "author_reported_params_m":11.8,"test_evaluated":False}
    t.save(run/"smoke_report.json",r);print(json.dumps(r,indent=2),flush=True)
    del m,weights;gc.collect();torch.cuda.empty_cache()
    print("SMOKE COMPLETE; no training or test inference. Next: pilot",flush=True)

def train(asset,mode):
    existing=completed(mode)
    if existing:print("ALREADY COMPLETED",json.dumps(existing,indent=2),flush=True);return
    pilot=completed("pilot") if mode=="full" else None
    if mode=="full":t.require(pilot is not None,"Run successful pilot first")
    epochs=1 if mode=="pilot" else 100
    run=OUT/mode/t.stamp();run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    t.save(run/"architecture_assumptions.json",ASSUMPTIONS)
    t.seed();start=time.perf_counter()
    try:
        model=YOLO(str(asset))
        cfg=t.js(SUITE/"reference_config.json")
        cfg.update(epochs=epochs,batch=1,amp=False,save_period=1,patience=0,resume=False)
        cfg.pop("trainer",None)
        t.save(run/"requested_config.json",cfg)
        check={};state={"best":-1.,"epoch":0,"seen":0}
        def on_start(tr):
            m=tr.model
            t.require(isinstance(m,NanoFig4Model),"Trainer substituted a standard model")
            t.require(list(m.stride.int().tolist())==[16,32],"Wrong detection scales")
            trn={Path(p).resolve() for p in tr.train_loader.dataset.im_files}
            val={Path(p).resolve() for p in tr.test_loader.dataset.im_files}
            t.require(trn=={p.resolve() for p in t.images(SUITE/"dataset/train/images")} and
                      val=={p.resolve() for p in t.images(SUITE/"dataset/val/images")},"Loader mismatch")
            check.update({"train":len(trn),"val":len(val),"params":sum(p.numel() for p in m.parameters()),
                          "initial_state_sha256":state_digest(m),"topology":m.nano_topology,
                          "transferred_keys":m.transferred_keys})
            if pilot:
                t.require(check["initial_state_sha256"]==pilot["initial_state_sha256"],"Pilot/full initial state differs")
            t.save(run/"loader_and_initialization.json",check)
        def on_epoch(tr):
            ep=int(tr.epoch)+1
            if ep<=state["seen"]:return
            state["seen"]=ep
            ap=float(tr.metrics["metrics/mAP50(B)"])
            t.require(math.isfinite(ap),"Nonfinite validation metric")
            if ap>state["best"]:state.update(best=ap,epoch=ep)
            if mode=="full" and ep>=20 and ep-state["epoch"]>=15:
                tr.stop=True;print(f"EARLY STOP epoch={ep} best={state['epoch']} mAP50={state['best']:.5f}",flush=True)
        model.add_callback("on_train_start",on_start)
        model.add_callback("on_fit_epoch_end",on_epoch)
        model.train(trainer=NanoTrainer,data=str(SUITE/"data.yaml"),project=str(run),name="training",exist_ok=False,**cfg)
        t.require(check.get("train")==1604 and check.get("val")==149,"Dataset audit missing")
        tr=run/"training";rows=t.rows(tr/"results.csv");actual=len(rows)
        t.require(1<=actual<=epochs and [int(float(r["epoch"])) for r in rows]==list(range(1,actual+1)),"Noncontiguous epochs")
        for r in rows:t.metric_row(r)
        best=max(rows,key=lambda r:float(r["metrics/mAP50(B)"]));ep=int(float(best["epoch"]))
        t.require(actual==epochs or (actual>=20 and actual-ep>=15),"Unexpected exit before patience")
        src=tr/"weights"/f"epoch{ep-1}.pt"
        ck=torch.load(src,map_location="cpu",weights_only=False)
        t.require(ck["epoch"]==ep-1,"Checkpoint epoch mismatch")
        m=ck.get("ema")
        if m is None:m=ck.get("model")
        t.require(isinstance(m,NanoFig4Model),"Wrong saved architecture")
        for k,v in m.state_dict().items():
            if v.is_floating_point():t.require(torch.isfinite(v).all().item(),"Nonfinite selected weight: "+k)
        del ck,m
        sel=run/"selected_map50";sel.mkdir();dst=sel/f"best_map50_epoch{ep:03d}.pt";t.copy(src,dst,t.sha(src))
        r={"status":"PASSED","model":MODEL_NAME,"method":ASSUMPTIONS["label"],
           "mode":mode,"planned_epochs":epochs,"training_epochs":actual,"selected_epoch":ep,
           **t.metric_row(best),"checkpoint":str(dst.relative_to(t.ROOT)),"sha256":t.sha(dst),
           "initial_sha256":t.sha(asset),"source_sha256":t.sha(SCRIPT),
           "author_commit":COMMIT,"author_module_sha256":SOURCE_HASHES,
           "initial_state_sha256":check["initial_state_sha256"],"parameters":check["params"],
           "batch":1,"backend":"ultralytics","test_evaluated":False,
           "training_status":"EARLY_STOPPED" if actual<epochs else "COMPLETED_BUDGET",
           "seconds":time.perf_counter()-start,"assumptions":ASSUMPTIONS}
        t.save(run/"completion.json",r);print(json.dumps(r,indent=2),flush=True)
    except BaseException as exc:
        t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise
    finally:gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","pilot","full"))
    a=p.parse_args()
    asset=verify_sources()
    if a.mode=="smoke":smoke(asset)
    else:train(asset,a.mode)
    print("NO HELD-OUT TEST INFERENCE.",flush=True)

if __name__=="__main__":
    # Pickle all custom classes under an importable module name.
    from run_s2shipnet_sar_nano_reimpl_v1 import main as run_main
    run_main()
