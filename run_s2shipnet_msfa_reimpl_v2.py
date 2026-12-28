#!/usr/bin/env python3
"""MSFA-YOLO independent, paper-based SSTD comparison.
Z. Liangjun et al., IEEE Access 12 (2024), DOI 10.1109/ACCESS.2024.3365777,
Figs. 1, 4, 5 and equations 6-9. Not the authors' official implementation.
Uses frozen Table 2 train/validation data only. Test is never accessed.
"""
from __future__ import annotations
import argparse, copy, gc, hashlib, inspect, json, math, shutil, time, traceback
from pathlib import Path
import run_s2shipnet_table2_v1 as t
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv
from ultralytics.models.yolo.detect import DetectionTrainer

SUITE=t.ROOT/"results/table2_comparison_v1/20261226T220047163471Z_ab954ed2"
OUT=SUITE/"msfa_reimplementation_v2"
SCRIPT=Path(__file__).resolve()
MODEL_NAME="msfa_yolo_paper_reimplementation"
C2F_INDICES=(2,4,6,8)
ASSUMPTIONS={
 "reference":"IEEE Access 2024, DOI 10.1109/ACCESS.2024.3365777, Figs.1,4,5 and eqs.6-9",
 "status":"independent paper-based reimplementation; not verified against authors' source or weights",
 "backbone":"YOLOv8n graph, all four backbone C2f blocks contain SE bottlenecks. Figure 4: SE channel gating of first conv output before second conv and residual addition. Native channel widths/repeats retained; SE reduction ratio 16 assumed.",
 "denseaspp":"Replaces SPPF at layer 9; dense concatenation of input and three 3x3 conv outputs at dilation rates (1,3,5); branch width output_channels//4 and final 1x1 projection assumed. Native neck and three detection heads intact.",
 "loss":"Wise-IoU v3 replaces CIoU regression term; alpha=1.9, delta=3 per paper; EMA momentum=0.01 assumed. Preserve native DFL, score weighting and assigned target boxes. Retain native BCE classification, necessary for ship/background scoring despite paper prose claiming zero BCE for one class.",
 "initialization":"Frozen YOLOv8n COCO-compatible weights. Replace SPPF with fresh DenseASPP and add fresh SE gates; retain weights of compatible unchanged convs.",
 "protocol":"Common 1604 labeled SSTD train (676 real+928 synthetic), 149 real validation; 1024 px, GPU, FP32 batch 4; AdamW common Table 2 reference settings; min20/max100/patience15 on validation mAP50. Not original paper's 300 epochs SGD batch16.",
 "label":"MSFA-YOLO (paper-based reimplementation)"
}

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


class SEGate(nn.Module):
    def __init__(self,c):
        super().__init__()
        r=max(1,c//16)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.fc=nn.Sequential(nn.Conv2d(c,r,1),nn.ReLU(inplace=True),
                              nn.Conv2d(r,c,1),nn.Sigmoid())
    def forward(self,x):
        return x*self.fc(self.pool(x))

class SEBottleneck(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.cv1=old.cv1
        self.cv2=old.cv2
        self.add=old.add
        self.se=SEGate(self.cv1.conv.out_channels)
    def forward(self,x):
        y=self.cv2(self.se(self.cv1(x)))
        return x+y if self.add else y

class DenseASPP(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        width=max(1,cout//4)
        self.blocks=nn.ModuleList(Conv(cin+j*width,width,k=3,s=1,d=d)
                                  for j,d in enumerate((1,3,5)))
        self.project=Conv(cin+3*width,cout,k=1,s=1)
    def forward(self,x):
        features=[x]
        for block in self.blocks:
            features.append(block(torch.cat(features,1)))
        return self.project(torch.cat(features,1))

class WiseBoxLoss(nn.Module):
    """WIoUv3 from the paper, with original native DFL and weighting retained.
    Bind against installed BboxLoss signature rather than assuming the exact
    Ultralytics minor-version positional argument list.
    """
    def __init__(self,native):
        super().__init__()
        self.native=native
        self.register_buffer("mean_iou_loss",torch.tensor(1.0))
        self.calls=0
    def forward(self,*args,**kwargs):
        bound=inspect.signature(self.native.forward).bind(*args,**kwargs).arguments
        required=("pred_bboxes","target_bboxes","target_scores","target_scores_sum","fg_mask")
        t.require(all(k in bound for k in required),"Unrecognized native BboxLoss signature: "+str(tuple(bound)))
        ordinary=self.native(*args,**kwargs)
        t.require(isinstance(ordinary,(tuple,list)) and len(ordinary)==2,"Expected native box loss and DFL")
        _,dfl=ordinary
        mask=bound["fg_mask"]
        p=bound["pred_bboxes"][mask].float()
        g=bound["target_bboxes"][mask].float()
        if p.numel()==0:
            return p.sum(),dfl
        eps=1e-7
        inter=(torch.minimum(p[:,2:],g[:,2:])-torch.maximum(p[:,:2],g[:,:2])).clamp_min(0).prod(-1)
        area_p=(p[:,2:]-p[:,:2]).clamp_min(0).prod(-1)
        area_g=(g[:,2:]-g[:,:2]).clamp_min(0).prod(-1)
        iou=inter/(area_p+area_g-inter+eps)
        liou=(1-iou).clamp(0,1)
        diag=(torch.maximum(p[:,2:],g[:,2:])-torch.minimum(p[:,:2],g[:,:2])).square().sum(-1)
        centers=((p[:,:2]+p[:,2:]-g[:,:2]-g[:,2:])*0.5).square().sum(-1)
        distance=torch.exp(centers/(diag.detach()+eps))
        if torch.is_grad_enabled():
            with torch.no_grad():
                self.mean_iou_loss.lerp_(liou.detach().mean(),0.01)
        beta=liou.detach()/self.mean_iou_loss.clamp_min(eps)
        focus=beta/(3.0*torch.pow(beta.new_tensor(1.9),beta-3.0))
        w=bound["target_scores"].sum(-1)[mask].float()
        wiou=(focus*distance*liou*w).sum()/bound["target_scores_sum"]
        self.calls+=1
        return wiou,dfl

def clone_cfg(weights):
    cfg=copy.deepcopy(weights.yaml)
    t.require(len(cfg["backbone"])==10 and len(cfg["head"])==13,"Unexpected YOLOv8n graph")
    t.require(cfg["head"][-1][0]==[15,18,21],"Unexpected YOLOv8n detection routes")
    cfg["nc"]=1
    cfg["head"][-1][3]=[1]
    return cfg

class MSFAFigModel(DetectionModel):
    def __init__(self,cfg,weights,ch=3,verbose=True):
        super().__init__(cfg=cfg,ch=ch,nc=1,verbose=verbose)
        t.require(len(self.model)==23 and self.stride.int().tolist()==[8,16,32],"Unexpected YOLOv8n graph")
        src=weights.state_dict()
        matching={k:src[k] for k,v in self.state_dict().items()
                  if not k.startswith("model.9.") and k in src and src[k].shape==v.shape}
        t.require(bool(matching),"No compatible pretrained weights")
        self.load_state_dict(matching,strict=False)
        topo=[]
        for i in C2F_INDICES:
            old=self.model[i]
            t.require(hasattr(old,"m") and len(old.m)>0,"Unexpected C2f module")
            old.m=nn.ModuleList(SEBottleneck(b) for b in old.m)
            old.type="C2fSE (paper)"
            old.np=sum(p.numel() for p in old.parameters())
            topo.append([i,"C2fSE",len(old.m),old.cv2.conv.out_channels])
        old=self.model[9]
        cin=old.cv1.conv.in_channels
        cout=old.cv2.conv.out_channels
        self.model[9]=graph_metadata(DenseASPP(cin,cout),old)
        topo.append([9,"DenseASPP",cin,cout,[1,3,5]])
        self.msfa_topology=topo
        self.transferred_keys=sorted(matching)
        self.msfa_assumptions=ASSUMPTIONS
    def init_criterion(self):
        criterion=super().init_criterion()
        t.require(hasattr(criterion,"bbox_loss"),"Expected native YOLOv8 detection criterion")
        criterion.bbox_loss=WiseBoxLoss(criterion.bbox_loss).to(next(self.parameters()).device)
        return criterion

class MSFATrainer(DetectionTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        t.require(weights is not None,"Frozen COCO YOLOv8n weights required")
        return MSFAFigModel(clone_cfg(weights),weights,ch=3,verbose=verbose)

def verify_sources():
    t.verify(SUITE)
    asset=SUITE/"initial_assets/yolov8n/yolov8n.pt"
    pilot=t.completed(SUITE,"pilot","yolov8n")
    t.require(pilot is not None and t.sha(asset)==pilot["initial_sha256"],"Frozen YOLOv8n initial asset mismatch")
    return asset

def loss_tensors(x):
    # Ultralytics releases can return tensors, dicts or nested sequences.
    if torch.is_tensor(x):
        yield x
    elif isinstance(x,dict):
        for v in x.values():
            yield from loss_tensors(v)
    elif isinstance(x,(list,tuple)):
        for v in x:
            yield from loss_tensors(v)

def loss_report(x):
    if torch.is_tensor(x):
        t.require(torch.isfinite(x).all().item(), "Nonfinite smoke loss tensor")
        return x.detach().float().cpu().tolist()
    if isinstance(x,dict):
        return {str(k):loss_report(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [loss_report(v) for v in x]
    if isinstance(x,(int,float)):
        t.require(math.isfinite(x), "Nonfinite smoke loss scalar")
        return x
    if x is None or isinstance(x,str):
        return x
    return str(type(x).__name__)

def smoke_objective(loss):
    if torch.is_tensor(loss):
        return loss.sum()
    if isinstance(loss,dict):
        # Prefer an explicitly named aggregate over duplicated components.
        for key in ("total_loss","loss_total","loss"):
            value=loss.get(key)
            if torch.is_tensor(value) and value.requires_grad:
                return value.sum()
    parts=[v.sum() for v in loss_tensors(loss) if v.requires_grad]
    t.require(bool(parts),"No differentiable loss in smoke output")
    return torch.stack(parts).sum()

def smoke(asset):
    run=OUT/"smoke"/t.stamp()
    run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,run/"source_snapshot.py")
    t.seed()
    weights=YOLO(str(asset)).model
    m=MSFAFigModel(clone_cfg(weights),weights,verbose=False).cuda().train()
    m.args=copy.deepcopy(DEFAULT_CFG)
    # Actual loss path, including positive assignments and WIoU gradients.
    batch={"img":torch.rand(2,3,128,128,device="cuda"),
           "cls":torch.zeros(2,1,device="cuda"),
           "batch_idx":torch.tensor([0,1],device="cuda"),
           "bboxes":torch.tensor([[0.5,0.5,0.25,0.25],[0.45,0.55,0.2,0.3]],device="cuda")}
    print("GPU:",torch.cuda.get_device_name(0),flush=True)
    loss,items=m.loss(batch)
    print("Smoke loss type:",type(loss).__name__,"items type:",type(items).__name__,flush=True)
    loss_values=loss_report(loss)
    item_values=loss_report(items)
    objective=smoke_objective(loss)
    t.require(objective.requires_grad and torch.isfinite(objective).all().item(),"Nonfinite or detached smoke objective")
    objective.backward()
    t.require(isinstance(m.criterion.bbox_loss,WiseBoxLoss) and m.criterion.bbox_loss.calls>0,"Wise-IoU path not exercised")
    t.require(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in m.parameters()),"Nonfinite gradients")
    for idx in C2F_INDICES:
        t.require(all(p.grad is not None for b in m.model[idx].m for p in b.se.parameters()),"Missing SE gradients")
    t.require(all(p.grad is not None for p in m.model[9].parameters()),"Missing DenseASPP gradients")
    r={"status":"PASSED","model":MODEL_NAME,"source_sha256":t.sha(SCRIPT),
       "initial_asset_sha256":t.sha(asset),"device":torch.cuda.get_device_name(0),
       "parameters":sum(p.numel() for p in m.parameters()),
       "head_strides":m.stride.int().tolist(),"topology":m.msfa_topology,
       "smoke_loss":loss_values,
       "loss_items":item_values,
       "smoke_objective":objective.detach().float().cpu().item(),
       "wiou_calls":m.criterion.bbox_loss.calls,"assumptions":ASSUMPTIONS,
       "test_evaluated":False}
    t.save(run/"smoke_report.json",r)
    print(json.dumps(r,indent=2),flush=True)
    del m,weights;gc.collect();torch.cuda.empty_cache()
    print("SMOKE COMPLETE; no training or test inference. Next: pilot",flush=True)

def completed(mode):
    paths=list((OUT/mode).glob("*/completion.json"))
    t.require(len(paths)<=1,"Multiple successful trials; inspect before choosing")
    if not paths:return None
    r=t.js(paths[0])
    t.require(r["source_sha256"]==t.sha(SCRIPT) and t.sha(t.ROOT/r["checkpoint"])==r["sha256"],"Completed artifact changed")
    return r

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
        cfg.update(epochs=epochs,batch=4,device=0,amp=False,save_period=1,patience=0,resume=False)
        cfg.pop("trainer",None)
        t.save(run/"requested_config.json",cfg)
        check={};state={"best":-1.,"epoch":0,"seen":0}
        def on_start(tr):
            m=tr.model
            t.require(isinstance(m,MSFAFigModel),"Trainer substituted a standard model")
            t.require(list(m.stride.int().tolist())==[8,16,32],"Wrong detection scales")
            t.require(next(m.parameters()).is_cuda,"GPU training required")
            trn={Path(p).resolve() for p in tr.train_loader.dataset.im_files}
            val={Path(p).resolve() for p in tr.test_loader.dataset.im_files}
            t.require(trn=={p.resolve() for p in t.images(SUITE/"dataset/train/images")} and
                      val=={p.resolve() for p in t.images(SUITE/"dataset/val/images")},"Loader mismatch")
            check.update({"train":len(trn),"val":len(val),"params":sum(p.numel() for p in m.parameters()),
                          "initial_state_sha256":state_digest(m),"topology":m.msfa_topology,
                          "transferred_keys":m.transferred_keys})
            if pilot:
                t.require(check["initial_state_sha256"]==pilot["initial_state_sha256"],"Pilot/full initial state differs")
            t.save(run/"loader_and_initialization.json",check)
        def on_epoch(tr):
            ep=int(tr.epoch)+1
            if ep<=state["seen"]:return
            state["seen"]=ep
            box_loss=getattr(getattr(tr.model,"criterion",None),"bbox_loss",None)
            t.require(isinstance(box_loss,WiseBoxLoss) and box_loss.calls>0,
                      "Training did not exercise Wise-IoU v3")
            ap=float(tr.metrics["metrics/mAP50(B)"])
            t.require(math.isfinite(ap),"Nonfinite validation metric")
            if ap>state["best"]:state.update(best=ap,epoch=ep)
            if mode=="full" and ep>=20 and ep-state["epoch"]>=15:
                tr.stop=True;print(f"EARLY STOP epoch={ep} best={state['epoch']} mAP50={state['best']:.5f}",flush=True)
        model.add_callback("on_train_start",on_start)
        model.add_callback("on_fit_epoch_end",on_epoch)
        model.train(trainer=MSFATrainer,data=str(SUITE/"data.yaml"),project=str(run),name="training",exist_ok=False,**cfg)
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
        t.require(isinstance(m,MSFAFigModel),"Wrong saved architecture")
        for k,v in m.state_dict().items():
            if v.is_floating_point():t.require(torch.isfinite(v).all().item(),"Nonfinite selected weight: "+k)
        del ck,m
        sel=run/"selected_map50";sel.mkdir();dst=sel/f"best_map50_epoch{ep:03d}.pt";t.copy(src,dst,t.sha(src))
        r={"status":"PASSED","model":MODEL_NAME,"method":ASSUMPTIONS["label"],
           "mode":mode,"planned_epochs":epochs,"training_epochs":actual,"selected_epoch":ep,
           **t.metric_row(best),"checkpoint":str(dst.relative_to(t.ROOT)),"sha256":t.sha(dst),
           "initial_sha256":t.sha(asset),"source_sha256":t.sha(SCRIPT),
           
           "initial_state_sha256":check["initial_state_sha256"],"parameters":check["params"],
           "batch":4,"backend":"ultralytics","test_evaluated":False,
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
    t.require(torch.cuda.is_available(),"CUDA GPU required; no CPU fallback")
    asset=verify_sources()
    if a.mode=="smoke":smoke(asset)
    else:train(asset,a.mode)
    print("NO HELD-OUT TEST INFERENCE.",flush=True)

if __name__=="__main__":
    # Pickle all custom classes under an importable module name.
    from run_s2shipnet_msfa_reimpl_v2 import main as run_main
    run_main()
