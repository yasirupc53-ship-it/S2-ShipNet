#!/usr/bin/env python3
"""SSTD qualitative figures 6, 8, 9, 10, 11 and optional new-image prediction.

Run in the ORIGINAL S2-ShipNet-Code WSL project, after the frozen Table 2 test
and successful Fig.7 campaign. Never changes training, checkpoints or metrics.
Generated SAR imagery and per-image output stay private/local.
"""
from __future__ import annotations
import argparse
import csv
import gc
import math
import shutil
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import analyze_s2shipnet_tables8_9_v2 as audit
import run_s2shipnet_table2_v1 as t

ROOT = t.ROOT
OUT = ROOT / "results/qualitative_figures_v1"
TEST = audit.TEST
ORDER = ("faster_rcnn", "yolov11n", "rtdetr_l", "s2shipnet")
NAMES = audit.METHODS
DISPLAY_CONF = .25
MATCH_IOU = .50
PINK = (255, 95, 192)
ORANGE = (255, 185, 35)

def match(preds, truth, conf=DISPLAY_CONF):
    """Confidence-ordered one-to-one matching; no GT-based detection changes."""
    kept = sorted([(float(s), b) for s, b in preds if s >= conf], key=lambda p: -p[0])[:300]
    remaining = set(range(len(truth)))
    states = []
    for score, box in kept:
        best = max(sorted(remaining), key=lambda i: audit.iou(box, truth[i]), default=None)
        hit = best is not None and audit.iou(box, truth[best]) >= MATCH_IOU
        if hit:
            remaining.remove(best)
        states.append((score, box, hit))
    return states, sorted(remaining)

def annotate(path, preds, gt=None, false_alarms=True):
    with Image.open(path) as src:
        img = src.convert("RGB")
    d = ImageDraw.Draw(img)
    w, h = img.size
    line = max(1, round(min(w,h)/400))
    if gt is None:
        states = [(s, b, True) for s,b in sorted(preds, key=lambda p:-p[0]) if s >= DISPLAY_CONF][:300]
        misses = []
    else:
        states, misses = match(preds,gt)
    for score, box, hit in states:
        d.rectangle(tuple(float(x) for x in box), outline=ORANGE, width=line)
        if not hit and false_alarms:
            ring(d,box,w,h,line,dashed=True)
    if gt is not None:
        for j in misses:
            ring(d,gt[j],w,h,line,dashed=False)
    tp = sum(int(hit) for _,_,hit in states)
    stats = {"predictions":len(states)}
    if gt is not None:
        stats.update(gt=len(gt),tp=tp,fp=len(states)-tp,fn=len(misses))
    return img,stats

def ring(draw,box,w,h,line,dashed=False):
    x1,y1,x2,y2=map(float,box)
    cx,cy=(x1+x2)/2,(y1+y2)/2
    radius=max(min(w,h)*.015, math.hypot(x2-x1,y2-y1)/2+line*2)
    coords=(cx-radius,cy-radius,cx+radius,cy+radius)
    width=max(2,line)
    if dashed:
        for start in range(0,360,60):
            draw.arc(coords,start,start+36,fill=PINK,width=width)
    else:
        draw.ellipse(coords,outline=PINK,width=width)

def save_grid(run, filename, columns, rows, panels, legend=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(rows),len(columns),figsize=(8.4,2.6*len(rows)+.4),squeeze=False)
    fig.subplots_adjust(left=.12,right=.99,top=.95,bottom=.075,wspace=.035,hspace=.04)
    for col,(label,name) in enumerate(columns):
        axes[0,col].set_title(label,fontsize=10)
        for i,row in enumerate(rows):
            a=axes[i,col]
            a.imshow(panels[(row,name)],interpolation="nearest")
            a.set_xticks([]);a.set_yticks([])
            for spine in a.spines.values(): spine.set_visible(False)
            if col==0: a.set_ylabel(row,fontsize=10,rotation=90,labelpad=7)
    if legend: fig.text(.53,.018,legend,ha="center",fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(run/f"{filename}.{ext}",dpi=600,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)

def scene_sets(names,gt,hashes,args):
    import generate_s2shipnet_fig7_gradcam_v1 as grad
    import generate_s2shipnet_fig7_v1 as base
    # Fig.6 exactly matches the established Fig.7 scene manifest.
    models, original=grad.frozen_selection()
    fig6=[(r["scenario"],r["name"]) for r in original]
    labels=t.rows(base.SCENES)
    require_names={r["image"] for r in labels}
    t.require(len(labels)==len(names)==147 and require_names==set(names),"Scene review incomplete")
    scenes={r["image"]:r["scenario"] for r in labels}
    for r in labels:
        t.require(r["image_sha256"]==hashes[r["image"]],"Scene image hash changed")
    t.require(Counter(scenes.values())=={"Offshore":92,"Harbor":23,"Dense Clutter":32},"Scene counts changed")
    # Predetermined visual examples using annotations only, never detection scores.
    dense=sorted((n for n in names if scenes[n]=="Dense Clutter" and gt[n]),key=lambda n:(len(gt[n]),n))
    t.require(len(dense)>=3,"Missing dense clutter scenes")
    selected=args.clutter or [dense[round((len(dense)-1)*p)] for p in (.25,.50,.75)]
    t.require(len(set(selected))==3 and all(n in dense for n in selected),"Select three unique dense clutter test images")
    fig8=[(f"Scene {i+1}",n) for i,n in enumerate(selected)]
    scales=("large","medium","small"); used=set(); fig10=[]
    for i,k in enumerate(scales):
        bounds=audit.AREAS[k]
        count=lambda n:sum(audit.inrange(b,bounds) for b in gt[n])
        candidates=[n for n in names if count(n)>0 and n not in used]
        t.require(bool(candidates),"No distinct eligible "+k+" test image")
        n=args.scale[i] if args.scale else min(candidates,key=lambda n:(-count(n),-count(n)/len(gt[n]),n))
        t.require(n in candidates,"Scale example lacks an eligible "+k+" GT box or is repeated")
        used.add(n);fig10.append((k.capitalize()+" ships",n))
    return models,fig6,fig8,fig10

def make_cam(run,model_record,paths,chosen):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import generate_s2shipnet_fig7_v1 as base
    import generate_s2shipnet_fig7_gradcam_v1 as grad
    import generate_s2shipnet_fig7_gradcam_v2 as fixed
    grad.native_boxes_scores=fixed.corrected_parser
    model=base.read_model(model_record)
    panels={}
    try:
        for name in sorted(set(n for _,n in chosen)):
            rgb,x,g=base.read_input(paths[name])
            raw,meta=grad.gradcam(model,"s2shipnet",x)
            norm,blend,note=grad.overlay(raw,rgb,g)
            d=run/"gradcam"/Path(name).stem
            d.mkdir(parents=True,exist_ok=False)
            for stride,a in raw.items():np.save(d/f"gradcam_stride{stride}.npy",a,allow_pickle=False)
            np.save(d/"normalized_native.npy",norm,allow_pickle=False)
            Image.fromarray(blend).save(d/"overlay.png")
            t.save(d/"metadata.json",{"image":name,"image_sha256":t.sha(paths[name]),
                "checkpoint_sha256":model_record["sha256"],"geometry":g,**meta,**note})
            panels[("SAR scene",name)]=rgb
            panels[("Grad-CAM",name)]=blend
            print("GRAD-CAM",name,"targets",meta["targets"],"degenerate",note["degenerate"],flush=True)
            del x,raw,norm
    finally:
        del model;gc.collect();torch.cuda.empty_cache()
    return panels

def figures(args,run):
    names,gt,pred,hashes,paths,sources=audit.load_data()
    models,fig6,fig8,fig10=scene_sets(names,gt,hashes,args)
    selection={"Fig6":fig6,"Fig8_and_9":fig8,"Fig10_and_11":fig10}
    t.save(run/"protocol.json",{"source_test_protocol_sha256":t.sha(TEST/"protocol.json"),
        "prediction_sources":sources,"selection":selection,
        "selection_note":"Fig6 matches frozen Fig7; Fig8 uses GT-count quartiles, Fig10 uses most eligible GT boxes in each size band; explicit user filenames may override. No detector-score-based image selection.",
        "display_confidence":DISPLAY_CONF,"display_matching_iou":MATCH_IOU,
        "figure10_note":"Images selected to contain each named size band; all detections and GT sizes remain visible.",
        "training_performed":False,"test_metric_recalculated":False,
        "source_sha256":t.sha(Path(__file__))})
    print("SELECTED:",selection,flush=True)
    # Render every proposed-model held-out prediction, using saved authentic results.
    d=run/"s2shipnet_all_147_test_images"
    d.mkdir()
    counts=[]
    for n in sorted(names):
        img,stats=annotate(paths[n],pred["s2shipnet"][n],gt[n])
        img.save(d/(Path(n).stem+".png"))
        counts.append({"image":n,**stats})
    t.csvout(run/"display_threshold_counts.csv",counts)
    print("RENDERED 147 STORED HELD-OUT PREDICTIONS:",d,flush=True)
    for number,chosen,fp in ((6,fig6,True),(8,fig8,False),(10,fig10,False)):
        panels={}
        for model in ORDER:
            for _,n in chosen:
                img,_=annotate(paths[n],pred[model][n],gt[n],false_alarms=fp)
                panels[(NAMES[model],n)]=img
        legend="Orange: detection; pink solid: missed ship"
        if fp: legend+="; pink dashed: false alarm"
        legend+=" (confidence ≥ 0.25; match IoU ≥ 0.50)"
        save_grid(run,f"Fig{number}_detections",chosen,[NAMES[x] for x in ORDER],panels,legend)
        print("FIGURE",number,"COMPLETE",flush=True)
    if args.mode=="all":
        proposed=next(m for m in models if m["id"]=="s2shipnet")
        panels=make_cam(run,proposed,paths,fig8+fig10)
        for num,chosen in ((9,fig8),(11,fig10)):
            save_grid(run,f"Fig{num}_GradCAM",chosen,["SAR scene","Grad-CAM"],panels,
                      "Normalized Grad-CAM (per image); genuine model gradients")
            print("FIGURE",num,"COMPLETE",flush=True)
    t.save(run/"completion.json",{"status":"PASSED","heldout_images_rendered":147,
           "figures":[6,8,10]+([9,11] if args.mode=="all" else []),
           "training_performed":False,"new_detection_predictions_saved":False,
           "gradcam_performed":args.mode=="all",
           "protocol_sha256":t.sha(run/"protocol.json")})

def predict(args,run):
    """Fresh proposed-model inference for supplied images, not Table 2 evaluation."""
    from ultralytics import YOLO
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    t.verify_runtime()
    record=t.FROZEN["s2shipnet"]
    ck=ROOT/record["checkpoint"]
    t.require(t.sha(ck)==record["sha256"],"Frozen proposed checkpoint changed")
    model=YOLO(str(ck))
    t.require(isinstance(model.model,E2DetectionModel) and getattr(model.model,"same_encoder",None) is not None,"Expected complete proposed architecture")
    source=args.source.resolve()
    allowed=t.EXTS
    if source.is_dir():files=sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in allowed)
    else: files=[source] if source.is_file() and source.suffix.lower() in allowed else []
    t.require(bool(files),"No supported image files at "+str(source))
    records=[]
    for i,p in enumerate(files):
        dig=t.sha(p)
        result=model.predict(source=str(p),imgsz=1024,conf=DISPLAY_CONF,iou=.7,max_det=300,device=0,
                             quantize=None,augment=False,verbose=False,save=False)[0]
        xy=result.boxes.xyxy.detach().cpu().numpy()
        scores=result.boxes.conf.detach().cpu().numpy()
        classes=result.boxes.cls.detach().cpu().numpy()
        t.require(np.isfinite(xy).all() and np.isfinite(scores).all() and (classes==0).all(),"Invalid predictions")
        t.require(t.sha(p)==dig,"Input changed during prediction")
        name=f"{i+1:04d}_{p.stem}.png"
        img,stats=annotate(p,list(zip(scores,xy)))
        img.save(run/name)
        records.append({"image":str(p),"image_sha256":dig,"output":name,"predictions":stats["predictions"],
                        "boxes":[{"xyxy":b.tolist(),"score":float(s)} for s,b in zip(scores,xy)]})
        print("PREDICTED",p.name,"ships",len(xy),flush=True)
    t.save(run/"predictions.json",{"checkpoint":str(ck.relative_to(ROOT)),"checkpoint_sha256":record["sha256"],
           "selected_epoch":32,"training_performed":False,"accuracy_evaluation_performed":False,
           "confidence":DISPLAY_CONF,"nms_iou":.7,"imgsz":1024,"max_det":300,
           "note":"Fresh whole-image inference; image provenance and independent holdout status not assumed. Large scenes may require a separately documented tiled-inference protocol.",
           "images":records})
    t.save(run/"completion.json",{"status":"PASSED","images":len(files),"training_performed":False})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("overlays","all","predict"))
    p.add_argument("--source",type=Path,help="Image or directory for fresh proposed-model prediction")
    p.add_argument("--clutter",nargs=3,metavar="FILENAME",help="Optional three exact test filenames for Figs 8/9")
    p.add_argument("--scale",nargs=3,metavar="FILENAME",help="Optional large, medium, small exact test filenames for Figs 10/11")
    args=p.parse_args()
    if args.mode=="predict" and args.source is None:p.error("predict requires --source")
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    shutil.copy2(Path(__file__).resolve(),run/"source_snapshot.py")
    print("QUALITATIVE RUN:",run,flush=True)
    try:
        if args.mode=="predict":predict(args,run)
        else:figures(args,run)
    except BaseException as exc:
        t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()})
        raise
    print("COMPLETE:",run,flush=True)
    print("NO TRAINING; ALL IMAGE OUTPUTS LOCAL ONLY.",flush=True)
if __name__=="__main__":main()
