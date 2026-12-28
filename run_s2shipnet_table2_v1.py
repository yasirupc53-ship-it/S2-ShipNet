#!/usr/bin/env python3
"""Table 2 training-only campaign, original S2-ShipNet WSL environment.
Reuse frozen E0 and E3, train actual standard comparison architectures.
NO held-out test inference. Exact RT-DETR+, MSFA-YOLO, SAR-NanoShipNet
are not silently substituted. Standard RT-DETR-L is explicitly named.
"""
from __future__ import annotations
import argparse, csv, gc, hashlib, json, math, os, random, shutil, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone
import uuid

ROOT=Path.cwd().resolve()
OUT=ROOT/"results/table2_comparison_v1"
T6=ROOT/"results/table6_synthetic_ablation_v1/20261226T153832803270Z_94df9bd3"
DATA=T6/"data/real_plus_synthetic"
CANON=ROOT/"datasets/s2shipnet_final_v2"
NATIVE={"yolov11n":"yolo11n.pt","yolov8n":"yolov8n.pt","rtdetr_l":"rtdetr-l.pt"}
CUSTOM=("faster_rcnn","retinanet","detr")
ORDER=("yolov11n","faster_rcnn","rtdetr_l","yolov8n","retinanet","detr")
LABELS={"yolov11n":"YOLO11n","yolov8n":"YOLOv8n","rtdetr_l":"RT-DETR-L (standard, not RT-DETR+)","faster_rcnn":"Faster R-CNN ResNet50-FPN","retinanet":"RetinaNet ResNet50-FPN","detr":"DETR ResNet50"}
FROZEN={
"yolov12n":{"method":"YOLOv12n","training_epochs":300,"selected_epoch":34,
"checkpoint":"results/baseline_yolo12n/full/20261225T171119290442245Z/selected_map50/20261225T232216583743Z/best_map50_epoch034.pt",
"sha256":"c8bc0d97e531876cc8713b8c04229eff4d21c31a1fff406b512817511b4d6a14"},
"s2shipnet":{"method":"S²-ShipNet E3","training_epochs":300,"selected_epoch":32,
"checkpoint":"results/stage2_e3_v1/full/20261226T073357868974Z_c8a1b34a/selected_map50/20261226T111813537757Z_364cb91e/best_map50_epoch032.pt",
"sha256":"c1b493b50502f90334bb470338abec8849e71bec3c323edf31ed46b45ca62acf"}}
SIZE=1024
SEED=42
FULL_EPOCHS=100
EXTS={".png",".jpg",".jpeg",".tif",".tiff",".bmp"}


def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def js(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def save(p,o):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(o,f,indent=2,allow_nan=False);f.write("\n")

def rows(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]

def csvout(p,rs):
    require(rs,"Empty CSV")
    with Path(p).open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def copy(src,dst,digest):
    require(not dst.exists() and sha(src)==digest,"Source changed or destination exists: "+str(src))
    shutil.copy2(src,dst);require(sha(dst)==digest,"Copy mismatch")

def images(folder):return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)

def verify_runtime():
    import torch,torchvision,ultralytics
    require(torch.cuda.is_available() and torch.__version__=="2.7.1+cu128","Use verified WSL torch environment")
    require(ultralytics.__version__=="8.4.257","Ultralytics version differs")
    return {"torch":torch.__version__,"torchvision":torchvision.__version__,"ultralytics":ultralytics.__version__,"gpu":torch.cuda.get_device_name(0),"python":sys.version}

def frozen():
    for name,r in FROZEN.items():
        require(sha(ROOT/r["checkpoint"])==r["sha256"],"Frozen checkpoint changed: "+name)

def prepare():
    import yaml
    s=OUT/stamp();s.mkdir(parents=True,exist_ok=False)
    print("TABLE 2 SUITE:",s,flush=True)
    try:
        save(s/"runtime.json",verify_runtime());frozen()
        shutil.copy2(Path(__file__).resolve(),s/"source_snapshot.py")
        t=js(T6/"protocol.json")
        require(t["status"]=="FROZEN" and t["variants"]["real_plus_synthetic"]["manifest_sha256"]==sha(DATA/"dataset_manifest.csv"),"Table6 dataset manifest changed")
        require(t["config_sha256"]==sha(T6/"reference_e3_config.json"),"Reference configuration changed")
        cfg=js(T6/"reference_e3_config.json")
        require(cfg["imgsz"]==SIZE and cfg["batch"]==4 and cfg["seed"]==SEED and cfg["optimizer"]=="AdamW" and cfg["lr0"]==.001,"Unexpected protocol")
        save(s/"reference_config.json",cfg)
        for split in ("train","val"):
            (s/"dataset"/split/"images").mkdir(parents=True)
            (s/"dataset"/split/"labels").mkdir()
        data=[];counts={"real":0,"synthetic":0,"val":0};seen=set()
        for r in rows(DATA/"dataset_manifest.csv"):
            if r["supervision"]!="manual":continue
            split=r["split"];require(split in ("train","val"),"Non-training/validation row")
            src=(ROOT/r["source_image"]).resolve();label=(ROOT/r["source_label"]).resolve()
            require(src.parent==(CANON/split/"images").resolve() and label.parent==(CANON/split/"labels").resolve(),"Not canonical manual input")
            require(src.stem==label.stem and r["image_sha256"] not in seen,"Duplicate/mismatched sample")
            seen.add(r["image_sha256"])
            dst=s/"dataset"/split/"images"/src.name;lab=s/"dataset"/split/"labels"/label.name
            copy(src,dst,r["image_sha256"]);copy(label,lab,r["label_sha256"])
            typ=r["source_type"] if split=="train" else "val";counts[typ]+=1
            data.append(dict(split=split,source_type=typ,image=str(dst.relative_to(s)),label=str(lab.relative_to(s)),image_sha256=r["image_sha256"],label_sha256=r["label_sha256"]))
            if len(data)%200==0:print("Verified copies:",len(data),flush=True)
        require(counts=={"real":676,"synthetic":928,"val":149},"Wrong counts: "+str(counts))
        csvout(s/"dataset_manifest.csv",data)
        with (s/"data.yaml").open("x") as f:yaml.safe_dump({"path":str(s/"dataset"),"train":"train/images","val":"val/images","nc":1,"names":{0:"ship"}},f,sort_keys=False)
        save(s/"reused_checkpoints.json",FROZEN)
        save(s/"protocol.json",{"status":"FROZEN","source_sha256":sha(Path(__file__).resolve()),"manifest_sha256":sha(s/"dataset_manifest.csv"),"yaml_sha256":sha(s/"data.yaml"),"config_sha256":sha(s/"reference_config.json"),"counts":counts,"new_epochs":100,"reused_epochs":300,"selection":"highest validation mAP50","note":"Baselines use 1604 manual real+synthetic images. Reused E3 adds 190 SGPLG views. Reused E0/E3 trained 300 epochs; new models 100. Native framework and native losses retained; custom models use gradient accumulation, frozen BatchNorm statistics, approximate common optimizer schedule and square validation. Exact training budgets and backend details are disclosed. No test inference."})
        print("PREPARATION PASSED: 1604 train, 149 val; existing YOLOv12n and E3 preserved.",flush=True)
        print("NEXT: python run_s2shipnet_table2_v1.py pilot --suite",s.relative_to(ROOT),flush=True)
    except BaseException as exc:
        save(s/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise

def verify(s):
    require(s.parent==OUT.resolve(),"Wrong suite path")
    p=js(s/"protocol.json");frozen()
    require(p["source_sha256"]==sha(Path(__file__).resolve()) and p["manifest_sha256"]==sha(s/"dataset_manifest.csv") and p["yaml_sha256"]==sha(s/"data.yaml") and p["config_sha256"]==sha(s/"reference_config.json"),"Suite content changed")
    require(js(s/"runtime.json")==verify_runtime(),"Runtime changed")
    data=rows(s/"dataset_manifest.csv");counts={"train":0,"val":0}
    for r in data:
        require(sha(s/r["image"])==r["image_sha256"] and sha(s/r["label"])==r["label_sha256"],"Overlay changed")
        counts[r["split"]]+=1
    require(counts=={"train":1604,"val":149},"Counts changed")
    for split in counts:
        require(set(images(s/"dataset"/split/"images"))=={s/r["image"] for r in data if r["split"]==split},"Unexpected overlay images")
        require(set((s/"dataset"/split/"labels").glob("*.txt"))=={s/r["label"] for r in data if r["split"]==split},"Unexpected overlay labels")
    print("TABLE 2 TRAIN/VAL AUDIT PASSED; NO TEST INFERENCE",flush=True)
    return p

def seed():
    import numpy as np
    import torch
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)

def initial_native(s,name):
    from ultralytics import YOLO,RTDETR
    cls=RTDETR if name=="rtdetr_l" else YOLO
    folder=s/"initial_assets"/name;folder.mkdir(parents=True,exist_ok=True)
    asset=folder/NATIVE[name];report=folder/"initial.json"
    if report.exists():
        require(sha(asset)==js(report)["sha256"],"Initial asset changed")
        return cls(str(asset)),asset
    require(not asset.exists(),"Unverified initial asset; preserve it and inspect manually")
    previous=Path.cwd()
    try:
        os.chdir(folder)
        model=cls(NATIVE[name])
    finally:os.chdir(previous)
    if not asset.is_file():
        ck=Path(str(getattr(model,"ckpt_path","")))
        require(ck.is_file(),"Official pretrained asset missing after load")
        copy(ck,asset,sha(ck))
    require(asset.is_file() and len(model.names)==80,"Expected official COCO-pretrained model")
    save(report,{"sha256":sha(asset),"asset":str(asset),"official_name":NATIVE[name],"pretraining":"COCO","architecture":type(model.model).__name__})
    return model,asset

def metric_row(r):
    p,q=float(r["metrics/precision(B)"]),float(r["metrics/recall(B)"])
    z={"precision":p,"recall":q,"f1":2*p*q/(p+q) if p+q else 0.,
       "map50":float(r["metrics/mAP50(B)"]),"map50_95":float(r["metrics/mAP50-95(B)"])}
    require(all(math.isfinite(v) and 0<=v<=1 for v in z.values()),"Invalid metrics")
    return z

def native_train(s,run,name,epochs,batch):
    import torch
    model,asset=initial_native(s,name)
    cfg=js(s/"reference_config.json")
    cfg.update(epochs=epochs,batch=batch,save_period=1,patience=0,resume=False)
    # Same original YOLO training config; retain RT-DETR native architecture/loss.
    cfg.pop("trainer",None)
    check={}
    def on_start(t):
        train={Path(p).resolve() for p in t.train_loader.dataset.im_files}
        val={Path(p).resolve() for p in t.test_loader.dataset.im_files}
        require(train=={p.resolve() for p in images(s/"dataset/train/images")} and val=={p.resolve() for p in images(s/"dataset/val/images")},"Actual dataset mismatch")
        check.update({"train":len(train),"val":len(val),"parameters":sum(p.numel() for p in t.model.parameters()),"optimizer":type(t.optimizer).__name__})
        save(run/"loader_check.json",check)
    model.add_callback("on_train_start",on_start)
    save(run/"requested_config.json",cfg)
    model.train(data=str(s/"data.yaml"),project=str(run),name="training",exist_ok=False,**cfg)
    require(check.get("train")==1604 and check.get("val")==149,"Loader audit missing")
    tr=run/"training";rs=rows(tr/"results.csv")
    require([int(float(r["epoch"])) for r in rs]==list(range(1,epochs+1)),"Incomplete training")
    for r in rs:metric_row(r)
    r=max(rs,key=lambda r:float(r["metrics/mAP50(B)"]));ep=int(float(r["epoch"]))
    source=tr/"weights"/f"epoch{ep-1}.pt"
    require(source.is_file(),"Selected periodic checkpoint missing")
    ck=torch.load(source,map_location="cpu",weights_only=False)
    require(ck["epoch"]==ep-1,"Checkpoint epoch differs");del ck
    selected=run/"selected_map50";selected.mkdir()
    dst=selected/f"best_map50_epoch{ep:03d}.pt";copy(source,dst,sha(source))
    return {"selected_epoch":ep,**metric_row(r),"checkpoint":str(dst.relative_to(ROOT)),"sha256":sha(dst),"initial_sha256":sha(asset),"batch":batch,"parameters":check["parameters"],"backend":"ultralytics"}

def build_custom(name,initial=True,config=None):
    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn,FasterRCNN_ResNet50_FPN_Weights,retinanet_resnet50_fpn,RetinaNet_ResNet50_FPN_Weights
    if name=="faster_rcnn":
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        model=fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
                   weights_backbone=None,min_size=SIZE,max_size=SIZE,trainable_backbone_layers=5,
                   box_score_thresh=.001,box_nms_thresh=.7,box_detections_per_img=300)
        model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,2)
        return model,{"kind":name,"weights":"FasterRCNN_ResNet50_FPN_Weights.DEFAULT","classes":2}
    if name=="retinanet":
        from torchvision.models.detection.retinanet import RetinaNetClassificationHead
        model=retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT,
                 weights_backbone=None,min_size=SIZE,max_size=SIZE,trainable_backbone_layers=5,
                 score_thresh=.001,nms_thresh=.7,detections_per_img=300)
        model.head.classification_head=RetinaNetClassificationHead(model.backbone.out_channels,model.anchor_generator.num_anchors_per_location()[0],1)
        return model,{"kind":name,"weights":"RetinaNet_ResNet50_FPN_Weights.DEFAULT","classes":1}
    if name=="detr":
        from transformers import DetrConfig,DetrForObjectDetection
        if initial:
            model=DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50",num_labels=1,ignore_mismatched_sizes=True, id2label={0:"ship"},label2id={"ship":0})
        else:
            cfg=DetrConfig.from_dict(config["hf_config"]);cfg.use_pretrained_backbone=False
            model=DetrForObjectDetection(cfg)
        return model,{"kind":name,"weights":"facebook/detr-resnet-50","hf_config":model.config.to_dict()}
    raise ValueError(name)

def custom_initial(s,name):
    import torch
    folder=s/"initial_assets"/name;folder.mkdir(parents=True,exist_ok=True)
    path=folder/"initial_state.pt";report=folder/"initial.json"
    if report.exists():
        require(sha(path)==js(report)["sha256"],"Initial custom asset changed")
        payload=torch.load(path,map_location="cpu",weights_only=False)
        model,_=build_custom(name,False,payload["config"])
        model.load_state_dict(payload["state"],strict=True)
        return model,payload["config"],path
    require(not path.exists(),"Unverified initial state")
    seed();model,c=build_custom(name)
    torch.save({"state":model.state_dict(),"config":c},path)
    save(report,{"sha256":sha(path),"config":c})
    return model,c,path

def loader(s,split,batch):
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.cfg import get_cfg
    import torch
    cfg=get_cfg(overrides=js(s/"reference_config.json"))
    # Same Ultralytics augmentation implementation; square batches for custom backends.
    ds=YOLODataset(img_path=str(s/"dataset"/split/"images"),imgsz=SIZE,batch_size=batch,
               augment=split=="train",hyp=cfg,rect=False,cache=False,single_cls=False,
               stride=32,pad=0.0 if split=="train" else .5,task="detect",
               data={"nc":1,"names":{0:"ship"},"channels":3})
    require(set(Path(p).resolve() for p in ds.im_files)==set(images(s/"dataset"/split/"images")),"Custom loader mismatch")
    rng=torch.Generator();rng.manual_seed(SEED)
    return torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=split=="train",num_workers=2,
                       pin_memory=True,collate_fn=ds.collate_fn,generator=rng,persistent_workers=True)

def unpack(batch,name):
    import torch
    x=batch["img"].cuda(non_blocking=True).float()/255
    cls=batch["cls"].view(-1).long().cuda()
    bi=batch["batch_idx"].view(-1).long().cuda()
    boxes=batch["bboxes"].cuda().float()
    targets=[]; truths=[]
    h,w=x.shape[-2:]
    for i in range(len(x)):
        b=boxes[bi==i];c=cls[bi==i];require((c==0).all().item(),"Unexpected class")
        xyxy=torch.cat([b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2],1).clamp(0,1)
        xyxy=xyxy*torch.tensor([w,h,w,h],device=x.device)
        valid=(xyxy[:,2]>xyxy[:,0])&(xyxy[:,3]>xyxy[:,1])
        xyxy=xyxy[valid];c=c[valid];b=b[valid]
        truths.append(xyxy)
        if name=="detr":targets.append({"class_labels":c,"boxes":b.clamp(0,1)})
        else:targets.append({"boxes":xyxy,"labels":c+int(name=="faster_rcnn")})
    return x,targets,truths

def detr_image(x):
    import torch
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std

def loss_for(model,name,x,y):
    if name=="detr":return model(pixel_values=detr_image(x),labels=y).loss
    return sum(model(list(x),y).values())

def infer_custom(model,name,x):
    import torch
    from torchvision.ops import nms
    if name=="detr":
        result=model(pixel_values=detr_image(x))
        sc=result.logits.softmax(-1)[...,0]
        b=result.pred_boxes
        xyxy=torch.cat([b[...,:2]-b[...,2:]/2,b[...,:2]+b[...,2:]/2],-1).clamp(0,1)
        xyxy=xyxy*x.new_tensor([x.shape[-1],x.shape[-2],x.shape[-1],x.shape[-2]])
        out=[]
        for boxes,scores in zip(xyxy,sc):
            keep=(scores>=.001)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
            # Native DETR does not require NMS.
            out.append((boxes[keep],scores[keep]))
        return out
    return [(v["boxes"],v["scores"]) for v in model(list(x))]

def evaluate_custom(model,name,dl):
    import numpy as np
    import torch
    from torchvision.ops import box_iou
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class
    from types import SimpleNamespace
    model.eval();all_tp=[];all_scores=[];all_cls=[];all_gt=[];seen=0
    # Use the installed Ultralytics IoU matching and AP routines.
    metric_context=SimpleNamespace(iouv=torch.linspace(.5,.95,10,device="cuda"))
    with torch.inference_mode():
        for batch in dl:
            x,y,gt=unpack(batch,name)
            preds=infer_custom(model,name,x)
            for (boxes,scores),truth in zip(preds,gt):
                require(torch.isfinite(boxes).all().item() and torch.isfinite(scores).all().item(),"Nonfinite prediction")
                scores=scores.float();box=boxes.float()
                if len(scores)>300:
                    idx=scores.topk(300).indices;box=box[idx];scores=scores[idx]
                pc=torch.zeros(len(scores),device="cuda")
                tc=torch.zeros(len(truth),device="cuda")
                iou=box_iou(truth.float(),box)
                tp=BaseValidator.match_predictions(metric_context,pc,tc,iou)
                all_tp.append(tp.cpu().numpy());all_scores.append(scores.cpu().numpy());all_cls.append(pc.cpu().numpy());all_gt.append(tc.cpu().numpy());seen+=1
    require(seen==149,"Wrong custom validation size")
    tp=np.concatenate(all_tp);scores=np.concatenate(all_scores);pred_cls=np.concatenate(all_cls);true_cls=np.concatenate(all_gt)
    if len(scores)==0 or not tp.any():return dict(precision=0.,recall=0.,f1=0.,map50=0.,map50_95=0.)
    ap=ap_per_class(tp,scores,pred_cls,true_cls,plot=False)
    p=float(np.mean(ap[2]));r=float(np.mean(ap[3]));a=np.asarray(ap[5])
    return dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,map50=float(a[:,0].mean()),map50_95=float(a.mean()))

def custom_train(s,run,name,epochs,pilot):
    import torch
    model,config,asset=custom_initial(s,name)
    model=model.cuda()
    dl=loader(s,"train",1);vl=loader(s,"val",1)
    ref=js(s/"reference_config.json")
    lr=float(ref["lr0"]);wd=float(ref["weight_decay"]);lrf=float(ref["lrf"])
    # Effective logical batch 4; microbatch=1 for 16GB GPU memory.
    # Nominal accumulation 64 mirrors the original YOLO nbs=64.
    acc=int(ref.get("nbs",64))
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd,betas=(float(ref.get("momentum",.937)),.999))
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    steps=len(dl);warmup=float(ref.get("warmup_epochs",3.0))
    cfg={"model":config,"epochs":epochs,"microbatch":1,"nominal_accumulation":acc,"optimizer":"AdamW","lr0":lr,"lrf":lrf,"weight_decay":wd,"warmup_epochs":warmup,"imgsz":SIZE,"augmentation":"same Ultralytics dataset transforms, square batches","pilot_max_steps":16 if pilot else None,"val_images":149}
    save(run/"requested_config.json",cfg)
    weights=run/"weights";weights.mkdir()
    metric_file=run/"results.csv";best=None;bestfile=None
    optimizer.zero_grad(set_to_none=True)
    for ep in range(1,epochs+1):
        model.train()
        # Frozen-stat normalization prevents batch-size-1 running-stat corruption.
        for mod in model.modules():
            if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm):mod.eval()
        limit=min(16,steps) if pilot else steps
        loss_sum=0.;n=0
        for j,batch in enumerate(dl):
            if j>=limit:break
            x,y,_=unpack(batch,name)
            progress=(ep-1+j/steps)
            factor=max(.01,min(1.,progress/max(warmup,.001))) if progress<warmup else (1-(ep-1)/max(epochs,1))*(1-lrf)+lrf
            for g in optimizer.param_groups:g["lr"]=lr*factor
            group_size=min(acc,limit-(j//acc)*acc)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                loss=loss_for(model,name,x,y)
            require(torch.isfinite(loss).item(),"Nonfinite custom loss")
            scaler.scale(loss/group_size).backward()
            if (j+1)%acc==0 or j+1==limit:
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
            loss_sum+=float(loss.detach());n+=1
        require(n==limit,"Incomplete custom training")
        metrics=evaluate_custom(model,name,vl);record={"epoch":ep,"train_batches":n,"train_loss":loss_sum/n,**metrics}
        require(all(math.isfinite(v) for v in record.values()),"Nonfinite metrics")
        with metric_file.open("x" if ep==1 else "a",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(record)); 
            if ep==1:w.writeheader()
            w.writerow(record)
        path=weights/f"epoch{ep:03d}.pt"
        torch.save({"epoch":ep,"state":model.state_dict(),"config":config,"metrics":metrics,"model_name":name},path)
        if ep%10==0 or ep==epochs:
            torch.save({"epoch":ep,"model_checkpoint":str(path),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict()},weights/f"optimizer_epoch{ep:03d}.pt")
        if best is None or metrics["map50"]>best["map50"]:best=record;bestfile=path
        print(f"{name} epoch {ep}/{epochs} loss={record['train_loss']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f} mAP50={metrics['map50']:.4f} mAP50:95={metrics['map50_95']:.4f}",flush=True)
    sel=run/"selected_map50";sel.mkdir()
    dst=sel/f"best_map50_epoch{best['epoch']:03d}.pt";copy(bestfile,dst,sha(bestfile))
    return {"selected_epoch":best["epoch"],**{k:best[k] for k in ("precision","recall","f1","map50","map50_95")},"checkpoint":str(dst.relative_to(ROOT)),"sha256":sha(dst),"initial_sha256":sha(asset),"batch":1,"nominal_accumulation":acc,"parameters":sum(p.numel() for p in model.parameters()),"backend":"transformers" if name=="detr" else "torchvision"}

def completed(s,mode,name):
    paths=list((s/mode/name).glob("*/completion.json"))
    require(len(paths)<=1,"Ambiguous successful runs")
    if not paths:return None
    r=js(paths[0]);require(r["source_sha256"]==sha(Path(__file__).resolve()) and r["protocol_sha256"]==sha(s/"protocol.json") and sha(ROOT/r["checkpoint"])==r["sha256"],"Completed run provenance changed")
    return r

def attempt(s,mode,name,batch):
    import torch
    ep=1 if mode=="pilot" else FULL_EPOCHS
    run=s/mode/name/stamp();run.mkdir(parents=True,exist_ok=False);seed()
    print("TABLE 2",mode.upper(),name,run,flush=True)
    try:
        start=time.perf_counter()
        if name in NATIVE:r=native_train(s,run,name,ep,batch)
        else:r=custom_train(s,run,name,ep,mode=="pilot")
        r.update(status="PASSED",model=name,method=LABELS[name],training_epochs=ep,mode=mode,
            pilot_smoke_only=mode=="pilot",source_sha256=sha(Path(__file__).resolve()),
            protocol_sha256=sha(s/"protocol.json"),test_evaluated=False,seconds=time.perf_counter()-start)
        save(run/"completion.json",r);print(json.dumps(r,indent=2),flush=True)
        return r
    except BaseException as exc:
        save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc(),"batch":batch})
        raise
    finally:gc.collect();torch.cuda.empty_cache()

def run_all(s,mode,names):
    import torch
    verify(s);success=[];errors=[]
    for name in names:
        try:
            existing=completed(s,mode,name)
            if existing:
                print("SKIP completed:",name,flush=True);success.append(existing);continue
            if mode=="full":
                pilot=completed(s,"pilot",name)
                require(pilot is not None,"Pilot has not passed for "+name)
                success.append(attempt(s,mode,name,pilot["batch"]))
            elif name in NATIVE:
                # Record every OOM attempt. A successful pilot freezes the batch
                # for its full run; batch differences must be reported.
                for b in (4,2,1):
                    try:
                        success.append(attempt(s,mode,name,b));break
                    except Exception as exc:
                        if b==1 or not ("out of memory" in str(exc).lower() or isinstance(exc,torch.cuda.OutOfMemoryError)):raise
                        print("OOM; retry fresh pilot at smaller batch:",b//2,flush=True);gc.collect();torch.cuda.empty_cache()
            else:success.append(attempt(s,mode,name,1))
        except Exception as exc:
            errors.append({"model":name,"error":repr(exc)})
            print("MODEL FAILED (preserved, continuing):",name,repr(exc),flush=True)
    summary={"mode":mode,"successful":success,"failures":errors,"reused":FROZEN,"test_evaluation_performed":False}
    save(s/(mode+"_summary_"+stamp()+".json"),summary)
    print("TABLE 2",mode.upper(),"SUMMARY (validation only)",flush=True)
    for r in success:print(r["model"],r["selected_epoch"],*[f"{100*r[k]:.2f}" for k in ("precision","recall","f1","map50","map50_95")],flush=True)
    for e in errors:print("FAILED:",e["model"],e["error"],flush=True)
    print("SUCCESS:",len(success),"/",len(names),"; held-out test NOT evaluated.",flush=True)
    if mode=="pilot":print("NEXT: python run_s2shipnet_table2_v1.py full --suite",s.relative_to(ROOT),flush=True)
    else:print("TRAINING FINISHED. Test evaluation is a separate future task.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","pilot","full"))
    p.add_argument("--suite",type=Path)
    p.add_argument("--models",default="all",help="Comma-separated IDs: "+",".join(ORDER))
    a=p.parse_args()
    if a.mode=="prepare":return prepare()
    require(a.suite is not None,"--suite required")
    names=ORDER if a.models=="all" else tuple(a.models.split(","))
    require(names and len(set(names))==len(names) and set(names)<=set(ORDER),"Invalid models")
    run_all((ROOT/a.suite).resolve(),a.mode,names)
if __name__=="__main__":main()
