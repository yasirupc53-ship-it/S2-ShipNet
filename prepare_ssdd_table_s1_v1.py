#!/usr/bin/env python3
"""Prepare a decontaminated SSDD benchmark without modifying source files.

Preserve the official 232 test IDs (last digit 1 or 9). Exclude training
copies identical in decoded grayscale pixels to any test image. Keep
remaining exact-duplicate groups together in train/validation. Save a
separate, reproducible VOC-to-YOLO dataset and full audit.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,random,shutil,xml.etree.ElementTree as ET
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from PIL import Image
import numpy as np

SEED=42
VAL_COUNT=116
AUDIT=Path("results/ssdd_dataset_audit_v1/20261227_185307_490040/audit.json")
OUT=Path("results/ssdd_table_s1_v1")

def need(condition,msg):
    if not condition: raise RuntimeError(msg)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def writej(p,obj):
    with Path(p).open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write("\n")

def writecsv(p,rows,fields=None):
    with Path(p).open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def convert(xml,w,h):
    x=ET.parse(xml).getroot()
    size=x.find("size")
    if size is not None:
        sw,sh=int(size.findtext("width")),int(size.findtext("height"))
        need((sw,sh)==(w,h),f"XML size mismatch: {xml}")
    boxes=[]
    for obj in x.findall("object"):
        need(obj.findtext("name").strip().lower()=="ship",f"Unexpected class: {xml}")
        b=obj.find("bndbox");need(b is not None,f"Missing box: {xml}")
        x1,y1,x2,y2=(float(b.findtext(k)) for k in ("xmin","ymin","xmax","ymax"))
        need(all(math.isfinite(v) for v in (x1,y1,x2,y2)) and
             0<=x1<x2<=w and 0<=y1<y2<=h,f"Invalid box: {xml}")
        # Treat supplied XML corners as continuous image coordinates; no
        # arbitrary clipping, shifting, or resizing of annotations.
        boxes.append(f"0 {(x1+x2)/(2*w):.10f} {(y1+y2)/(2*h):.10f} {(x2-x1)/w:.10f} {(y2-y1)/h:.10f}")
    return "\n".join(boxes)+("\n" if boxes else ""),len(boxes)

def deserialize_records(src):
    imgs=sorted((src/"Images").glob("*.jpg"))
    xmls={p.stem:p for p in (src/"labels").glob("*.xml")}
    need(len(imgs)==len(xmls)==1160 and {p.stem for p in imgs}==set(xmls),"Unexpected SSDD image/XML inventory")
    rows=[]
    for p in imgs:
        with Image.open(p) as im:
            w,h=im.size
            gray=im.convert("L")
            digest=hashlib.sha256(str((w,h)).encode()+gray.tobytes()).hexdigest()
            thumb=np.asarray(gray.resize((64,64),Image.Resampling.BILINEAR),dtype=np.int16)
            dh=np.asarray(gray.resize((9,8),Image.Resampling.BILINEAR))
            hsh=int.from_bytes(np.packbits((dh[:,1:]>dh[:,:-1]).ravel()).tobytes(),"big")
        xml=xmls[p.stem]
        label,n=convert(xml,w,h)
        rows.append(dict(image=p,xml=xml,width=w,height=h,instances=n,
            original_pool="test" if p.stem[-1] in "19" else "train_pool",
            pixel_sha256=digest,image_sha256=sha(p),xml_sha256=sha(xml),
            label=label,thumb=thumb,dhash=hsh))
    return rows

def grouped_validation(groups,target,seed):
    items=sorted(groups.items())
    random.Random(seed).shuffle(items)
    # Deterministic subset-sum: entire duplicate groups stay together.
    dp={0:()}
    for digest,recs in items:
        for count,selected in list(dp.items())[::-1]:
            n=count+len(recs)
            if n<=target and n not in dp: dp[n]=selected+(digest,)
        if target in dp:return set(dp[target])
    raise RuntimeError("Cannot achieve validation target without breaking duplicate groups")

def split_records(rows,target=VAL_COUNT):
    by_hash=defaultdict(list)
    for r in rows:by_hash[r["pixel_sha256"]].append(r)
    clean={}
    for digest,group in by_hash.items():
        has_test=any(r["original_pool"]=="test" for r in group)
        if has_test:
            for r in group:
                r["split"]="test" if r["original_pool"]=="test" else "excluded_train_duplicate_of_test"
        else:clean[digest]=group
    valset=grouped_validation(clean,target,SEED)
    for digest,group in clean.items():
        for r in group:r["split"]="val" if digest in valset else "train"
    pixel_sets={s:{r["pixel_sha256"] for r in rows if r["split"]==s}
                for s in ("train","val","test")}
    need(not pixel_sets["train"]&pixel_sets["val"] and not pixel_sets["train"]&pixel_sets["test"]
         and not pixel_sets["val"]&pixel_sets["test"],"Cross-split exact duplicate")
    return by_hash

def screen_near_duplicates(rows):
    # Conservative same-size screening. No claim of scene/parent independence:
    # shifted, rescaled, cropped or otherwise changed views can be missed.
    selected=[r for r in rows if r["split"] in ("train","val","test")]
    sizes=defaultdict(list)
    for r in selected:sizes[(r["width"],r["height"])].append(r)
    flags=[]
    for group in sizes.values():
        for i,a in enumerate(group):
            for b in group[i+1:]:
                if a["split"]==b["split"]:continue
                d=(a["dhash"]^b["dhash"]).bit_count()
                if d>4:continue
                mae=float(np.abs(a["thumb"]-b["thumb"]).mean())
                if mae<=1.5:
                    flags.append({"image_a":a["image"].name,"split_a":a["split"],
                                  "image_b":b["image"].name,"split_b":b["split"],
                                  "dhash_hamming":d,"thumbnail_mae_gray_levels":mae})
    return flags

def main():
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("SSDD"))
    parser.add_argument("--audit",type=Path,default=AUDIT)
    a=parser.parse_args()
    root=Path.cwd().resolve();src=a.root.resolve()
    prior=json.loads(a.audit.read_text())
    need(prior["images"]==1160 and prior["labels"]==1160 and not prior["issues"],"Prior audit not valid")
    run=(OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    run.mkdir(parents=True,exist_ok=False)
    print("PREPARING SSDD:",run,flush=True)
    shutil.copy2(Path(__file__).resolve(),run/"source_snapshot.py")
    shutil.copy2(a.audit,run/"prior_audit.json")
    try:
        rows=deserialize_records(src)
        need(Counter(r["original_pool"] for r in rows)=={"train_pool":928,"test":232},"Official split count mismatch")
        by_hash=split_records(rows)
        excluded=[r for r in rows if r["split"]=="excluded_train_duplicate_of_test"]
        expected={name for group in prior["cross_split_duplicates"] for name,pool in group if pool=="train_pool"}
        need({r["image"].name for r in excluded}==expected,"Cross-split duplicates changed since audit")
        counts=Counter(r["split"] for r in rows)
        instances=Counter()
        for r in rows:instances[r["split"]]+=r["instances"]
        need(counts["test"]==232 and counts["val"]==VAL_COUNT,"Invalid split counts")
        print("PARTITION COUNTS:",dict(counts),flush=True)
        print("SHIP COUNTS:",dict(instances),flush=True)
        near=screen_near_duplicates(rows)
        writecsv(run/"near_duplicate_candidates.csv",near,["image_a","split_a","image_b","split_b","dhash_hamming","thumbnail_mae_gray_levels"])
        print("Candidate near-duplicate cross-split pairs:",len(near),flush=True)
        for r in near[:20]:print(r,flush=True)
        manifest=[]
        dataset=run/"dataset"
        for sp in ("train","val","test"):
            for k in ("images","labels"):(dataset/sp/k).mkdir(parents=True,exist_ok=False)
        for i,r in enumerate(rows):
            s=r["split"]
            m={k:r[k] for k in ("original_pool","split","width","height","instances","pixel_sha256","image_sha256","xml_sha256")}
            m.update(source_image=str(r["image"].relative_to(root)) if r["image"].is_relative_to(root) else str(r["image"]),
                     source_xml=str(r["xml"].relative_to(root)) if r["xml"].is_relative_to(root) else str(r["xml"]),
                     image="",label="",label_sha256="")
            if s in ("train","val","test"):
                dst=dataset/s/"images"/r["image"].name
                lbl=dataset/s/"labels"/(r["image"].stem+".txt")
                shutil.copy2(r["image"],dst)
                need(sha(dst)==r["image_sha256"],f"Copy mismatch: {dst}")
                with lbl.open("x") as f:f.write(r["label"])
                m.update(image=str(dst.relative_to(run)),label=str(lbl.relative_to(run)),label_sha256=sha(lbl))
            manifest.append(m)
            if (i+1)%200==0:print(f"Processed {i+1}/{len(rows)}",flush=True)
        writecsv(run/"dataset_manifest.csv",manifest)
        writecsv(run/"excluded_training_duplicates.csv",[m for m in manifest if m["split"]=="excluded_train_duplicate_of_test"],list(manifest[0]))
        duplicates=[{"pixel_sha256":digest,"members":[{"image":r["image"].name,"split":r["split"],"instances":r["instances"]} for r in group]}
                    for digest,group in by_hash.items() if len(group)>1]
        writej(run/"duplicate_groups.json",duplicates)
        config={"path":str(dataset),"train":"train/images","val":"val/images","nc":1,"names":{0:"ship"}}
        for n,c in (("data_train.yaml",config),("data_test.yaml",{**config,"test":"test/images"})):
            with (run/n).open("x") as f:yaml.safe_dump(c,f,sort_keys=False)
        protocol={"status":"REVIEW_NEAR_DUPLICATES" if near else "PASSED_EXACT_AND_SCREEN",
                  "seed":SEED,"counts":dict(counts),"ship_counts":dict(instances),
                  "official_test_preserved":True,"excluded_only_from_original_training_pool":len(excluded),
                  "duplicate_group_count":len(duplicates),"cross_split_exact_duplicates":0,
                  "near_duplicate_candidates":len(near),
                  "near_duplicate_screen":"Same source size, dHash distance <=4, 64x64 grayscale MAE <=1.5; does not rule out shifted/cropped/multitemporal scene overlap",
                  "annotation_conversion":"Source XML continuous corners normalized by actual image width/height; no pixel shifts or clipping",
                  "manifest_sha256":sha(run/"dataset_manifest.csv"),
                  "train_yaml_sha256":sha(run/"data_train.yaml"),
                  "test_yaml_sha256":sha(run/"data_test.yaml"),
                  "source_sha256":sha(Path(__file__)),"prior_audit_sha256":sha(a.audit),
                  "training_performed":False,"test_inference_performed":False}
        writej(run/"protocol.json",protocol)
        print("SSDD PREPARATION:",protocol["status"],flush=True)
        print("RESULTS:",run,flush=True)
        print("NO TRAINING OR TEST INFERENCE PERFORMED.",flush=True)
    except BaseException as exc:
        writej(run/"failure.json",{"error":repr(exc)})
        raise

if __name__=="__main__":main()
