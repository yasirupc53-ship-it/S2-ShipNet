#!/usr/bin/env python3
"""Offline Table 8/9 analysis using frozen Table 2 SSTD test predictions.
No model loading, GPU inference, retraining or checkpoint selection.
Area-specific AP50: 101-point interpolated precision, one-to-one matching,
out-of-range GT and unmatched out-of-range detections ignored (COCO style).
Scene labels must be reviewed without model predictions. Generated thumbnails
are private dataset material and must not be published.
"""
from __future__ import annotations
import argparse, base64, csv, hashlib, html, io, json, math, shutil
from datetime import datetime, timezone
from pathlib import Path
import uuid
import numpy as np
from PIL import Image

ROOT=Path.cwd().resolve()
TEST=ROOT/"results/independent_test_table2_v1/20261227T094629416543Z_2573dfeb"
OUT=ROOT/"results/analysis_tables8_9_v1"
SCRIPT=Path(__file__).resolve()
EXPECTED_PROTOCOL="e40d2512680da4e16b7794c4fa4a8d4f7b0adf1d238d4bf689c20fa8c0ca7267"
METHODS={"faster_rcnn":"Faster R-CNN","yolov11n":"YOLOv11n","rtdetr_l":"RT-DETR-L","s2shipnet":"S²-ShipNet"}
AREAS={"small":(0,32**2),"medium":(32**2,96**2),"large":(96**2,math.inf)}
SCENES=("Offshore","Harbor","Dense Clutter","Uncertain")

def need(condition,message):
    if not condition:raise RuntimeError(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def savej(p,data):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(data,f,indent=2,allow_nan=False,default=lambda v: v.item());f.write("\n")
def readcsv(p):
    with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def savecsv(p,rows):
    need(bool(rows),"No rows to save")
    with Path(p).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def xywh_box(v,w,h):
    x,y,bw,bh=map(float,v)
    need(all(math.isfinite(q) for q in (x,y,bw,bh)) and bw>=0 and bh>=0,"Invalid box")
    return np.array([max(0,min(w,x)),max(0,min(h,y)),max(0,min(w,x+bw)),max(0,min(h,y+bh))],dtype=float)
def area(b):return max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
def iou(b,g):
    ix=max(0.,min(b[2],g[2])-max(b[0],g[0]))
    iy=max(0.,min(b[3],g[3])-max(b[1],g[1]))
    return ix*iy/max(1e-12,area(b)+area(g)-ix*iy)
def inrange(box,bounds):return bounds[0]<=area(box)<bounds[1]

def ap50(gt,preds,names,bounds=(0,math.inf)):
    """COCO-style evaluation for a single class and area band; non-crowd GT."""
    npos=0;ranked=[]
    for name in names:
        # Eligible ground truth takes precedence over ignored GT.
        targets=sorted(gt[name],key=lambda b:not inrange(b,bounds))
        ignored=[not inrange(b,bounds) for b in targets]
        npos+=sum(not b for b in ignored)
        matched=set()
        detections=sorted(preds.get(name,[]),key=lambda p:-p[0])[:300]
        for score,b in detections:
            best=-1;best_iou=.5
            for j,g in enumerate(targets):
                if j in matched:continue
                if best>=0 and not ignored[best] and ignored[j]:break
                v=iou(b,g)
                if v>=best_iou:best=j;best_iou=v
            if best>=0:
                matched.add(best)
                if not ignored[best]:ranked.append((score,1,0))
            elif inrange(b,bounds):
                ranked.append((score,0,1))
    if not npos:return None,npos
    if not ranked:return 0.,npos
    ranked.sort(key=lambda p:-p[0])
    a=np.asarray(ranked,dtype=float)
    tp=np.cumsum(a[:,1]);fp=np.cumsum(a[:,2])
    recall=tp/npos;precision=tp/np.maximum(tp+fp,1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    idx=np.searchsorted(recall,np.linspace(0,1,101),side="left")
    values=np.zeros(101);keep=idx<len(envelope);values[keep]=envelope[idx[keep]]
    return float(values.mean()),npos

def load_data(load_predictions=True):
    protocol=TEST/"protocol.json"
    need(sha(protocol)==EXPECTED_PROTOCOL,"Original Table 2 protocol changed")
    p=readj(protocol);done=readj(TEST/"completion.json")
    need(done["status"]=="PASSED" and done["models"]==10 and done["protocol_sha256"]==EXPECTED_PROTOCOL,"Incomplete Table 2 evaluation")
    need(p["images"]==147 and p["instances"]==1175,"Unexpected test counts")
    need(sha(TEST/"test_manifest.csv")==p["test_manifest_sha256"],"Test manifest changed")
    need(sha(TEST/"checkpoint_manifest.json")==p["checkpoint_manifest_sha256"],"Checkpoint manifest changed")
    ck={m["id"]:m for m in readj(TEST/"checkpoint_manifest.json")}
    rows=readcsv(TEST/"test_manifest.csv");need(len(rows)==147,"147 test images required")
    gt={};names=[];dims={};hashes={};paths={}
    for r in rows:
        image=TEST/r["image"];label=TEST/r["label"]
        need(sha(image)==r["image_sha256"] and sha(label)==r["label_sha256"],"Changed test image/label")
        name=image.name;need(name not in gt,"Duplicate filename")
        with Image.open(image) as im:w,h=im.size
        boxes=[]
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():continue
            c,x,y,bw,bh=map(float,line.split())
            need(c==0 and bw>0 and bh>0,"Invalid label")
            b=xywh_box(((x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h),w,h)
            need(area(b)>0,"Empty GT after clipping")
            boxes.append(b)
        need(len(boxes)==int(r["instances"]),"GT count mismatch")
        gt[name]=boxes;dims[name]=(w,h);names.append(name);hashes[name]=r["image_sha256"];paths[name]=image
    need(sum(map(len,gt.values()))==1175,"1175 GT boxes required")
    allpred={};sources={}
    if load_predictions:
        for model in METHODS:
            reports=list((TEST/"models"/model).glob("*/result.json"))
            need(len(reports)==1,"Unique test result required: "+model)
            r=readj(reports[0]);predfile=TEST/r["predictions"]
            need(r["status"]=="PASSED" and r["test_evaluated"] is True and r["training_performed"] is False
                and r["protocol_sha256"]==EXPECTED_PROTOCOL and r["checkpoint_sha256"]==ck[model]["sha256"]
                and r["images"]==147 and r["instances"]==1175 and sha(predfile)==r["predictions_sha256"],
                "Test report or prediction provenance mismatch: "+model)
            preds={name:[] for name in names}
            for pred in readj(predfile):
                name=pred["image"];score=float(pred["score"])
                need(name in gt and pred["class"]==0 and math.isfinite(score) and 0<=score<=1,"Invalid prediction")
                b=xywh_box(pred["bbox_xywh"],*dims[name])
                if area(b)>0:preds[name].append((score,b))
            allpred[model]=preds
            sources[model]={"report":str(reports[0].relative_to(ROOT)),"report_sha256":sha(reports[0]),"predictions_sha256":sha(predfile),"checkpoint_sha256":r["checkpoint_sha256"]}
    return names,gt,allpred,hashes,paths,sources

def new_run():
    d=OUT/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8])
    d.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SCRIPT,d/"source_snapshot.py")
    return d

def sizes():
    names,gt,preds,hashes,paths,sources=load_data()
    run=new_run()
    counts={k:sum(inrange(b,a) for bs in gt.values() for b in bs) for k,a in AREAS.items()}
    need(sum(counts.values())==1175,"Scale bands must partition GT")
    rows=[]
    print("TABLE 9 — GT COUNTS",counts,flush=True)
    for model,method in METHODS.items():
        values={}
        for group,bounds in AREAS.items():
            ap,n=ap50(gt,preds[model],names,bounds);need(n==counts[group],"Wrong area count")
            values[group+"_AP50_pct"]=None if ap is None else round(100*ap,6)
        rows.append({"model":model,"method":method,**values})
    savecsv(run/"table9.csv",rows)
    savej(run/"table9_protocol.json",{"source_test_protocol_sha256":EXPECTED_PROTOCOL,"image_count":147,
      "gt_count":1175,"size_bins":"Original image pixels, axis-aligned clipped bounding-box area. Small <1024; medium 1024 <= area <9216; large >=9216.",
      "algorithm":"COCO-style single-class AP50; 101 recall thresholds; out-of-band GT and unmatched out-of-band detections ignored; confidence >=0.001 inherited; max 300 detections per image.",
      "gt_counts":counts,"sources":sources,"source_sha256":sha(SCRIPT),"rows":rows})
    print("TABLE 9 TEST RESULTS (percent)")
    for r in rows:print(r["method"],*[f"{r[k+'_AP50_pct']:.2f}" if r[k+"_AP50_pct"] is not None else "N/A" for k in AREAS])
    print("RESULTS:",run,flush=True)
    return run

def scene_review():
    names,gt,_,hashes,paths,_=load_data(False)
    run=new_run()
    savecsv(run/"scene_labels_template.csv",[{"image":n,"image_sha256":hashes[n],"scenario":""} for n in names])
    # Local relative JPGs and review app; no predictions are shown or loaded.
    thumb=run/"thumbnails";thumb.mkdir()
    data=[]
    for i,n in enumerate(names):
        with Image.open(paths[n]) as image:
            image=image.convert("RGB");image.thumbnail((480,480))
            f=thumb/f"{i+1:03d}.jpg";image.save(f,quality=90)
        data.append({"image":n,"sha":hashes[n],"src":str(f.relative_to(run)).replace("\\","/")})
    js=json.dumps(data,ensure_ascii=True).replace("</","<\\/")
    page="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SSTD scene review</title>
<style>body{font:15px system-ui;margin:0;color:#1e293b;background:#f7f8fb}header{position:sticky;top:0;background:white;padding:16px 24px;border-bottom:1px solid #d3dae4;z-index:2}h1{font-size:21px;margin:0 0 8px}p{margin:6px 0;line-height:1.5}button,select{font:inherit;padding:9px;border:1px solid #a9b7c8;border-radius:6px;background:white;color:#122033}button{background:#174374;color:white;font-weight:600;cursor:pointer}button:disabled{opacity:.45}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px;padding:18px}.card{background:white;border:1px solid #d6dee9;padding:10px;border-radius:8px;display:flex;flex-direction:column;gap:8px}.card img{width:100%;height:210px;object-fit:contain;background:#151922}.name{overflow-wrap:anywhere;font-size:12px;color:#46556a}.ok{border-color:#72a28a}#count{font-weight:600;margin-right:12px}small{color:#516175}</style>
</head><body><header><h1>SSTD test scene review</h1><p>Classify each image from its SAR appearance only. Do not use detector outputs.</p><p><b>Dense Clutter:</b> severe bright non-ship interference or complex structures (takes priority over Harbor/Offshore). <b>Harbor:</b> visible port/coastal infrastructure without severe clutter. <b>Offshore:</b> open water without visible port/land or severe clutter. <b>Uncertain:</b> ambiguous; excluded and counted.</p><p><span id="count"></span><button id="save">Export completed CSV</button> <button id="draft">Save draft CSV</button> <label><small>Restore saved draft:</small> <input type="file" id="restore" accept=".csv"></label></p></header><main id="grid"></main><script>
const data=DATA_LITERAL;const choices=["","Offshore","Harbor","Dense Clutter","Uncertain"];const key="sstd_scene_review_"+data[0].sha;let saved={};try{saved=JSON.parse(localStorage.getItem(key)||"{}")}catch(e){}const grid=document.getElementById("grid");const controls=new Map();function update(){let n=0;for(const x of data){if(choices.slice(1).includes(saved[x.image]))n++}document.getElementById("count").textContent=n+" / "+data.length+" reviewed";document.getElementById("save").disabled=n!==data.length;try{localStorage.setItem(key,JSON.stringify(saved))}catch(e){}}for(const [i,x] of data.entries()){const card=document.createElement("section");card.className="card";const title=document.createElement("b");title.textContent="Image "+(i+1);const img=document.createElement("img");img.src=x.src;img.loading="lazy";img.alt=x.image;const nm=document.createElement("div");nm.className="name";nm.textContent=x.image;const sel=document.createElement("select");for(const v of choices){const op=document.createElement("option");op.value=v;op.textContent=v||"Select scenario";sel.append(op)}sel.value=choices.includes(saved[x.image])?saved[x.image]:"";sel.onchange=()=>{saved[x.image]=sel.value;card.classList.toggle("ok",!!sel.value);update()};card.classList.toggle("ok",!!sel.value);card.append(title,img,nm,sel);grid.append(card);controls.set(x.image,{sel,card})}function esc(v){return '"'+String(v??"").replaceAll('"','""')+'"'}function download(name){const lines=["image,image_sha256,scenario",...data.map(x=>[x.image,x.sha,saved[x.image]||""].map(esc).join(","))];const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\\n")],{type:"text/csv;charset=utf-8"}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}document.getElementById("save").onclick=()=>download("scene_labels.csv");document.getElementById("draft").onclick=()=>download("scene_labels_draft.csv");document.getElementById("restore").onchange=async e=>{const file=e.target.files[0];if(!file)return;const text=await file.text();const lookup=new Map(data.map(x=>[x.sha,x]));for(const line of text.split(/\\r?\\n/).slice(1)){const m=line.match(/^"((?:[^"]|"")*)","([a-f0-9]{64})","([^"]*)"$/);if(!m)continue;const x=lookup.get(m[2]);if(!x||x.image!==m[1].replaceAll('""','"')||!choices.includes(m[3]))continue;saved[x.image]=m[3];const c=controls.get(x.image);c.sel.value=m[3];c.card.classList.toggle("ok",!!m[3])}update()};update();
</script></body></html>""".replace("DATA_LITERAL",js)
    (run/"scene_review.html").write_text(page,encoding="utf-8")
    savej(run/"scene_review_protocol.json",{"source_test_protocol_sha256":EXPECTED_PROTOCOL,"images":147,
      "category_definition":"Mutually exclusive: Dense Clutter first; otherwise Harbor if visible port/coastal infrastructure; otherwise Offshore for open water; Uncertain for ambiguous. Review original SAR appearance without predictions.",
      "disclaimer":"Private local images only; do not upload thumbnails or review HTML to GitHub.","source_sha256":sha(SCRIPT)})
    print("SCENE REVIEW READY:",run/"scene_review.html",flush=True)
    print("Open in browser, categorize all images, export scene_labels.csv. Keep locally.",flush=True)
    return run

def scenes(labels):
    names,gt,preds,hashes,paths,sources=load_data()
    rows=readcsv(labels);need(len(rows)==147,"Classify all 147 test images")
    categories={k:[] for k in SCENES};seen=set()
    for r in rows:
        n=r["image"];c=r["scenario"].strip()
        need(n in gt and n not in seen and r["image_sha256"]==hashes[n] and c in SCENES,"Invalid/incomplete scene row: "+n)
        seen.add(n);categories[c].append(n)
    need(seen==set(names),"Missing image review")
    run=new_run();shutil.copy2(labels,run/"frozen_scene_labels.csv")
    counts={k:{"images":len(v),"gt":sum(len(gt[n]) for n in v)} for k,v in categories.items()}
    print("SCENE COUNTS:",counts)
    results=[]
    for model,method in METHODS.items():
        d={"model":model,"method":method}
        for cat in SCENES[:-1]:
            ap,num=ap50(gt,preds[model],categories[cat]);d[cat+"_AP50_pct"]=None if ap is None else round(100*ap,6)
        results.append(d)
    savecsv(run/"table8.csv",results)
    savej(run/"table8_protocol.json",{"source_test_protocol_sha256":EXPECTED_PROTOCOL,"scene_labels_sha256":sha(labels),
        "counts":counts,"note":"Reviewed mutually exclusive scene labels, Uncertain excluded; single-class COCO-style AP50, 101-point recall grid. Same frozen predictions; no inference or retuning.","sources":sources,"rows":results,"source_sha256":sha(SCRIPT)})
    print("TABLE 8 TEST RESULTS (percent)")
    for r in results:print(r["method"],*[f"{r[k+'_AP50_pct']:.2f}" if r[k+"_AP50_pct"] is not None else "N/A" for k in SCENES[:-1]])
    print("RESULTS:",run,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("sizes","prepare-scenes","scenes","all"))
    parser.add_argument("--labels",type=Path);a=parser.parse_args()
    if a.mode in ("sizes","all"):sizes()
    if a.mode in ("prepare-scenes","all"):scene_review()
    if a.mode=="scenes":
        need(a.labels is not None,"--labels is required");scenes(a.labels.resolve())

if __name__=="__main__":main()
