#!/usr/bin/env python3
"""Figure 12: inspect a local SAR scene, then tiled S2-ShipNet inference.

Run in the original S2-ShipNet-Code WSL environment. No training or upload.
Only already prepared 8-bit grayscale/RGB image intensity is accepted.
Native-resolution detections stored globally; bounded-size overview and native
zoom crops are generated. The full parent scene's independent-test status is
not assumed merely because it is in the provided folder.
"""
from __future__ import annotations
import argparse, csv, json, math, re, shutil, traceback
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import run_s2shipnet_table2_v1 as t

ROOT=t.ROOT
SIZE=1024
STRIDE=768
CONF=.25
LOCAL_IOU=.7
GLOBAL_IOU=.5
GOLD=(255,184,36)
MAX_PIL_PIXELS=50_000_000
SOURCE=ROOT/"large scene"
EXTS={".tif",".tiff",".png",".jpg",".jpeg",".bmp",".webp"}

def source_file(path):
    path=path.resolve()
    if path.is_file():return path
    t.require(path.is_dir(),"Source folder missing: "+str(path))
    files=sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        files=sorted(p for p in path.iterdir() if p.is_file() and not p.suffix and p.stat().st_size>0)
    t.require(len(files)==1,"Expected one image; specify --source with exact file path. Found: "+str([p.name for p in files]))
    return files[0]

def lineage(path):
    # Candidate links based on exact source stem or product ID; not a complete
    # parent-level leakage certificate. Search existing authoritative manifests.
    stem=path.stem.casefold()
    match=re.search(r"pds[_ -]?(\d+)",stem)
    product=match.group(1) if match else None
    def same(value):
        if not value:return False
        value=str(value).replace("\\","/").casefold()
        return Path(value).stem==stem or (product is not None and product in value)
    def rows(rel):
        p=ROOT/rel
        if not p.is_file():return []
        with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
    parts=rows("datasets/final_dataset_972_split/parent_partition.csv")
    generation=rows("datasets/final_dataset_972/manifests/generation_manifest.csv")
    templates=rows("datasets/manifests/ship_template_manifest.csv")
    lookup={r.get("parent"):r.get("partition","UNKNOWN") for r in parts}
    counts=Counter()
    examples=[]
    for r in generation:
        if same(r.get("source")) or same(r.get("parent")):
            partition=lookup.get(r.get("parent"),"UNKNOWN")
            counts[partition]+=1
            if len(examples)<8:examples.append({"source":r.get("source"),"parent":r.get("parent"),"partition":partition})
    direct=[{"parent":r.get("parent"),"partition":r.get("partition")}
            for r in parts if same(r.get("parent"))]
    template_count=sum(same(r.get("parent_image")) for r in templates)
    partitions=set(counts)|{r["partition"] for r in direct}
    if {"train","val"} & partitions:status="TRAIN_OR_VAL_PARENT_CANDIDATE_NOT_INDEPENDENT"
    elif partitions=={"test"}:status="TEST_PARENT_CANDIDATE_REQUIRES_REVIEW"
    else:status="PARENT_NOT_VERIFIED"
    return {"status":status,"product_id":product,"generation_candidate_partitions":dict(counts),
            "direct_parent_matches":direct,"example_generation_matches":examples,
            "template_candidate_matches":template_count,
            "manifest_rows":{"parent_partition":len(parts),"generation":len(generation),"templates":len(templates)},
            "note":"Name/product matches alone do not establish complete lineage. Treat as illustrative, not independent test, unless complete parent provenance is verified."}

class Reader:
    """Read exact original windows; use rasterio for large TIFF when installed."""
    def __init__(self,path):
        self.path=path
        self.ds=None;self.im=None;self.reason=None
        # Rasterio is optional. It provides bounded-memory window reads on GeoTIFF.
        if path.suffix.lower() in (".tif",".tiff"):
            try:
                import rasterio
            except ImportError:pass
            else:
                try:self.ds=rasterio.open(path)
                except Exception:pass
        if self.ds is not None:
            d=self.ds
            self.w,self.h=d.width,d.height
            ci=[v.name for v in d.colorinterp]
            self.meta={"backend":"rasterio","format":d.driver,"width":self.w,"height":self.h,
                       "bands":d.count,"dtype":list(d.dtypes),"color_interpretation":ci,
                       "nodata":None if d.nodata is None else str(d.nodata),
                       "crs":None if d.crs is None else str(d.crs)}
            if not all(x=="uint8" for x in d.dtypes):
                self.reason="Not uint8. Need documented original SAR intensity conversion before prediction."
            elif d.count==1 and ci[0] not in ("gray","undefined"):
                self.reason="Single band is not identified as grayscale intensity."
            elif d.count==3 and ci!=["red","green","blue"]:
                self.reason="Three bands not identified as RGB; cannot assume polarization channels are RGB."
            elif d.count not in (1,3):
                self.reason="Expected one grayscale band or three RGB bands."
        else:
            # Metadata inspection of this local user-supplied image is safe;
            # limit actual full-memory decode explicitly below.
            previous=Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS=None
            try:self.im=Image.open(path)
            finally:Image.MAX_IMAGE_PIXELS=previous
            im=self.im
            self.w,self.h=im.size
            self.meta={"backend":"Pillow","format":im.format,"width":self.w,"height":self.h,
                       "mode":im.mode,"frames":getattr(im,"n_frames",1)}
            if im.mode not in ("L","RGB"):
                self.reason="Not an 8-bit L/RGB display image. Need the documented SAR conversion."
            elif getattr(im,"n_frames",1)!=1:
                self.reason="Multiple frames/bands; specify an authorized prepared single image."
            elif self.w*self.h>MAX_PIL_PIXELS:
                self.reason="Large image requires rasterio window reading (for GeoTIFF) or an approved memory-safe raster reader."
        t.require(self.w>0 and self.h>0,"Invalid dimensions")
        self.meta["pixel_count"]=self.w*self.h
        self.meta["ready_for_prediction"]=self.reason is None
        self.meta["blocker"]=self.reason
    def __enter__(self):return self
    def __exit__(self,*exc):
        if self.ds is not None:self.ds.close()
        if self.im is not None:self.im.close()
    def window(self,x,y,w,h):
        t.require(self.reason is None,self.reason)
        if self.ds is not None:
            from rasterio.windows import Window
            a=self.ds.read(window=Window(x,y,w,h))
            # Do not apply any per-window normalization or stretches.
            a=np.moveaxis(a,0,-1)
            if a.shape[-1]==1:a=np.repeat(a,3,axis=-1)
        else:a=np.asarray(self.im.crop((x,y,x+w,y+h)).convert("RGB"))
        t.require(a.dtype==np.uint8 and a.shape==(h,w,3),"Unexpected image window")
        return np.ascontiguousarray(a)
    def overview(self,max_side=5000):
        q=min(1.,max_side/max(self.w,self.h))
        w,h=max(1,round(self.w*q)),max(1,round(self.h*q))
        if self.ds is not None:
            from rasterio.enums import Resampling
            a=self.ds.read(out_shape=(self.ds.count,h,w),resampling=Resampling.average)
            a=np.moveaxis(a,0,-1)
            if a.shape[-1]==1:a=np.repeat(a,3,axis=-1)
            return Image.fromarray(a)
        im=self.im.copy()
        im.thumbnail((w,h),Image.Resampling.LANCZOS)
        return im.convert("RGB")

def starts(n):
    if n<=SIZE:return [0]
    seq=list(range(0,n-SIZE+1,STRIDE))
    if seq[-1]!=n-SIZE:seq.append(n-SIZE)
    return seq

def ownership(seq,i,n):
    left=0. if i==0 else (seq[i-1]+SIZE+seq[i])/2
    right=float(n) if i==len(seq)-1 else (seq[i]+SIZE+seq[i+1])/2
    return left,right

def windows(w,h):
    xs,ys=starts(w),starts(h)
    for j,y in enumerate(ys):
        for i,x in enumerate(xs):
            a,b=ownership(xs,i,w);c,d=ownership(ys,j,h)
            yield x,y,min(SIZE,w-x),min(SIZE,h-y),(a,c,b,d)

def font(px):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"),size=px)

def draw(im,boxes,scores=None,scale=1.,offset=(0,0)):
    out=im.copy();d=ImageDraw.Draw(out)
    line=max(1,round(min(out.size)/400));fs=max(12,min(36,round(min(out.size)*.024)))
    f=font(fs) if scores is not None else None
    for i,b in enumerate(boxes):
        x1,y1,x2,y2=[float(v) for v in b]
        ox,oy=offset
        a=(x1-ox)*scale;c=(x2-ox)*scale
        z=(y1-oy)*scale;e=(y2-oy)*scale
        if c<=0 or e<=0 or a>=out.width or z>=out.height:continue
        a,c=[max(0,min(out.width-1,v)) for v in (a,c)]
        z,e=[max(0,min(out.height-1,v)) for v in (z,e)]
        if c < a or e < z:
            continue
        d.rectangle((a,z,c,e),outline=GOLD,width=line)
        if scores is not None:
            label=f"Ship {float(scores[i]):.2f}"
            bb=d.textbbox((0,0),label,font=f,stroke_width=1)
            tw,th=bb[2]-bb[0],bb[3]-bb[1]
            lx=max(0,min(a,out.width-tw-1));ly=z-th-3 if z>=th+3 else min(z+line,max(0,out.height-th-1))
            d.text((lx-bb[0],ly-bb[1]),label,font=f,fill=GOLD,stroke_width=1,stroke_fill=(35,35,35))
    return out

def select_zooms(boxes,w,h):
    # Nonoverlapping grid cells ordered by predicted ship density. These are
    # explicitly illustrative regions, not a quantitative sample or metric.
    cells=Counter()
    for b in boxes:
        cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        cells[(int(cx//SIZE)*SIZE,int(cy//SIZE)*SIZE)]+=1
    if not cells:return [(max(0,(w-SIZE)//2),max(0,(h-SIZE)//2))]
    selected=[]
    for (x,y),n in sorted(cells.items(),key=lambda pair:(-pair[1],pair[0][1],pair[0][0])):
        xy=(min(x,max(0,w-SIZE)),min(y,max(0,h-SIZE)))
        if xy not in selected:selected.append(xy)
        if len(selected)==3:break
    return selected

def inspect(path):
    with Reader(path) as r:
        info={"file":str(path),"sha256":t.sha(path),"image":r.meta,
              "tiles":len(starts(r.w))*len(starts(r.h)),"lineage":lineage(path)}
    print(json.dumps(info,indent=2,ensure_ascii=False),flush=True)
    return info

def predict(path):
    import torch
    from torchvision.ops import nms
    from ultralytics import YOLO
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    t.verify_runtime()
    record=t.FROZEN["s2shipnet"];ck=ROOT/record["checkpoint"]
    t.require(t.sha(ck)==record["sha256"],"Frozen S2-ShipNet checkpoint hash changed")
    with Reader(path) as r:
        t.require(r.reason is None,r.reason)
        original_sha=t.sha(path)
        run=ROOT/"results/figure12_large_scene_v1"/t.stamp()
        run.mkdir(parents=True,exist_ok=False)
        print("RUN:",run,flush=True)
        shutil.copy2(Path(__file__).resolve(),run/"source_snapshot.py")
        protocol={"source":str(path),"source_sha256":original_sha,"image":r.meta,
                  "lineage":lineage(path),"checkpoint":record,"tile_size":SIZE,"stride":STRIDE,
                  "overlap":SIZE-STRIDE,"confidence":CONF,"tile_nms_iou":LOCAL_IOU,
                  "global_nms_iou":GLOBAL_IOU,"tile_max_det":300,
                  "ownership":"Center of prediction must lie in midpoint-partitioned overlap ownership region.",
                  "normalization":"Original 8-bit values unchanged; grayscale replicated to RGB; pad partial edge windows with 114.",
                  "note":"Illustrative full-scene detection, no quantitative ground-truth evaluation or verified independent test claim.",
                  "training_performed":False}
        t.save(run/"protocol.json",protocol)
        try:
            model=YOLO(str(ck))
            t.require(isinstance(model.model,E2DetectionModel)
                      and getattr(model.model,"same_encoder",None) is not None,"Incorrect model architecture")
            total=len(starts(r.w))*len(starts(r.h))
            print("TILES:",total,"size",SIZE,"overlap",SIZE-STRIDE,flush=True)
            candidates=[];scores=[];tile_ref=[]
            with (run/"tile_predictions.jsonl").open("x",encoding="utf-8") as f:
                for i,(x,y,w,h,own) in enumerate(windows(r.w,r.h),1):
                    tile=r.window(x,y,w,h)
                    canvas=np.full((SIZE,SIZE,3),114,dtype=np.uint8)
                    canvas[:h,:w]=tile
                    # Native Ultralytics NumPy input convention: BGR.
                    result=model.predict(source=np.ascontiguousarray(canvas[:,:,::-1]),
                        imgsz=SIZE,rect=False,conf=CONF,iou=LOCAL_IOU,max_det=300,
                        device=0,augment=False,quantize=None,verbose=False,save=False)[0]
                    t.require(tuple(result.orig_shape)==(SIZE,SIZE),"Unexpected tile geometry")
                    b=result.boxes.xyxy.detach().cpu().numpy().astype(float)
                    s=result.boxes.conf.detach().cpu().numpy()
                    cls=result.boxes.cls.detach().cpu().numpy()
                    t.require(np.isfinite(b).all() and np.isfinite(s).all() and
                              ((s>=0)&(s<=1)).all() and (cls==0).all(),"Invalid tile predictions")
                    raw=[]
                    for box,score in zip(b,s):
                        a=box.copy();cx=(a[0]+a[2])/2+x;cy=(a[1]+a[3])/2+y
                        local_valid=(0<=cx-x<w and 0<=cy-y<h)
                        a[[0,2]]=np.clip(a[[0,2]],0,w)+x
                        a[[1,3]]=np.clip(a[[1,3]],0,h)+y
                        keep=bool(local_valid and own[0]<=cx<own[2] and own[1]<=cy<own[3]
                                  and a[2]>a[0] and a[3]>a[1] and score>=CONF)
                        raw.append({"xyxy_global":a.tolist(),"score":float(score),"accepted_ownership":keep})
                        if keep:candidates.append(a.tolist());scores.append(float(score));tile_ref.append(i)
                    f.write(json.dumps({"tile":i,"origin":[x,y],"size":[w,h],"ownership":own,"predictions":raw},allow_nan=False)+"\n")
                    if i==1 or i%20==0 or i==total:
                        f.flush()
                        print(f"TILE {i}/{total} detections {len(raw)} cumulative owned {len(candidates)}",flush=True)
            if candidates:
                indices=nms(torch.tensor(candidates,dtype=torch.float32),torch.tensor(scores,dtype=torch.float32),GLOBAL_IOU).tolist()
                boxes=[candidates[i] for i in indices];values=[scores[i] for i in indices]
            else:indices=[];boxes=[];values=[]
            t.require(t.sha(path)==original_sha,"Source image changed")
            t.save(run/"predictions_global_xyxy.json",{"image_sha256":original_sha,"checkpoint_sha256":record["sha256"],
                   "width":r.w,"height":r.h,"number_of_detections":len(boxes),
                   "detections":[{"xyxy":candidates[i],"score":scores[i],"tile":tile_ref[i]} for i in indices]})
            overview=r.overview()
            sx=overview.width/r.w;sy=overview.height/r.h
            display_boxes=[[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy] for b in boxes]
            annotated=draw(overview,display_boxes)
            annotated.save(run/"Fig12_overview.png")
            marked=annotated.copy();d=ImageDraw.Draw(marked);f=font(max(16,round(min(marked.size)/55)))
            zooms=[]
            for i,(x,y) in enumerate(select_zooms(boxes,r.w,r.h)):
                w,h=min(SIZE,r.w-x),min(SIZE,r.h-y)
                region=Image.fromarray(r.window(x,y,w,h))
                inds=[j for j,b in enumerate(boxes) if b[2]>x and b[0]<x+w and b[3]>y and b[1]<y+h]
                panel=draw(region,[boxes[j] for j in inds],[values[j] for j in inds],offset=(x,y))
                if w*h==0:continue
                label=chr(65+i)
                panel.save(run/f"Fig12_zoom_{label}.png")
                d.rectangle((x*sx,y*sy,(x+w)*sx,(y+h)*sy),outline=(70,235,255),width=max(2,round(min(marked.size)/180)))
                d.text((x*sx+4,y*sy+4),label,font=f,fill=(70,235,255),stroke_width=2,stroke_fill=(0,0,0))
                zooms.append({"label":label,"xywh":[x,y,w,h],"visible_prediction_boxes":len(inds),"file":f"Fig12_zoom_{label}.png"})
            marked.save(run/"Fig12_overview_zoom_locations.png")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            n=max(1,len(zooms))
            fig=plt.figure(figsize=(10,9))
            grid=fig.add_gridspec(2,n,height_ratios=(2,1),hspace=.12,wspace=.08)
            ax=fig.add_subplot(grid[0,:]);ax.imshow(marked);ax.axis("off")
            for i,z in enumerate(zooms):
                ax=fig.add_subplot(grid[1,i])
                with Image.open(run/z["file"]) as im:ax.imshow(im.copy())
                ax.set_title("Region "+z["label"],fontsize=11);ax.axis("off")
            fig.savefig(run/"Fig12_large_scene.png",dpi=450,bbox_inches="tight",pad_inches=.06)
            fig.savefig(run/"Fig12_large_scene.pdf",bbox_inches="tight",pad_inches=.06)
            plt.close(fig)
            t.save(run/"completion.json",{"status":"PASSED","tiles":total,"owned_candidates":len(candidates),
                   "merged_detections":len(boxes),"zoom_selection":"Illustrative regions with highest predicted ship density; not ground-truth evaluation.",
                   "zooms":zooms,"training_performed":False,"accuracy_evaluation_performed":False,
                   "protocol_sha256":t.sha(run/"protocol.json")})
            print("FIGURE 12 COMPLETE:",run,flush=True)
            print("MERGED PREDICTIONS:",len(boxes),flush=True)
        except BaseException as exc:
            t.save(run/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()})
            raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("inspect","predict"))
    p.add_argument("--source",type=Path,default=SOURCE)
    a=p.parse_args();path=source_file(a.source)
    if a.mode=="inspect":inspect(path)
    else:predict(path)
    print("NO TRAINING OR GITHUB UPLOAD.",flush=True)
if __name__=="__main__":main()
