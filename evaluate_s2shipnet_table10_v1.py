#!/usr/bin/env python3
"""Table 10: independent SSTD->SSDD and SSDD->SSTD inference.
Uses ONLY the frozen highest-validation-mAP50 proposed checkpoints.
No target-domain training, fine-tuning, adaptation, or choice using test metrics.
Cross-domain image-content screen before inference; stop on unresolved matches.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, shutil, time, traceback
from collections import Counter
from pathlib import Path
import run_s2shipnet_table2_v1 as t
import evaluate_s2shipnet_tables3_4_v1 as prior
import evaluate_s2shipnet_ssdd_table_s1_v1 as ssdd

ROOT=t.ROOT
SCRIPT=Path(__file__).resolve()
OUT=ROOT/"results/table10_cross_dataset_v1"
SSTD_TEST=ROOT/"results/independent_test_tables3_4_v1/20261226T151818025758Z_aecac5ea"
SSDD_TEST=ROOT/"results/independent_test_ssdd_table_s1_v1/20261227T182611544451Z_5fa0e772"
SSTD_TRAIN=ROOT/"results/stage2_e3_v1/full/20261226T073357868974Z_c8a1b34a"
SSTD_CK=ROOT/"results/stage2_e3_v1/full/20261226T073357868974Z_c8a1b34a/selected_map50/20261226T111813537757Z_364cb91e/best_map50_epoch032.pt"
SSTD_SHA="c1b493b50502f90334bb470338abec8849e71bec3c323edf31ed46b45ca62acf"
SSDD_CK=ROOT/"results/ssdd_table_s1_v1/20261227_185546_330476/proposed_v2_100epochs/20261227T164425607851Z_c1fa429f/final/20261227T175447125619Z_40c901c4/selected_map50/best_map50_epoch045.pt"
SSDD_SHA="80e355a4650e9823a2ffa33a3f9bad08cae3f1e06f9d13f04f92dba30a56dfad"
KEYS=("precision","recall","f1","map50","map50_95")
PROTOCOL=dict(prior.PROTOCOL)
DIRECTIONS=("SSTD_to_SSDD","SSDD_to_SSTD")
COUNTS={"SSTD":(147,1175),"SSDD":(232,546)}
def require(ok,msg):t.require(ok,msg)
def sha(p):return t.sha(p)
def rel(p):return str(Path(p).resolve().relative_to(ROOT))
def unique_completion(folder):
    reports=list(folder.glob("*/completion.json"))
    require(len(reports)==1,"Expected unique completed stage: "+str(folder))
    p=reports[0];return p,t.js(p)

def fixed_test():
    prior.check_run(SSTD_TEST)
    ssdd.check(SSDD_TEST)
    p=t.js(SSDD_TEST/"completion.json")
    require(p["status"]=="PASSED" and p["models"]==10 and p["images"]==232 and p["instances"]==546 and
            p["protocol_sha256"]==sha(SSDD_TEST/"protocol.json"),"SSDD test run not complete")
    r=list((SSTD_TEST/"Table3/E3").glob("*/result.json"))
    require(len(r)==1,"Expected completed SSTD E3 independent test")
    r=t.js(r[0])
    require(r["status"]=="PASSED" and r["test_evaluated"] is True and r["checkpoint_sha256"]==SSTD_SHA,"SSTD test report differs")
    r2=list((SSDD_TEST/"models/s2shipnet").glob("*/result.json"))
    require(len(r2)==1,"Expected completed SSDD E3 independent test")
    r2=t.js(r2[0])
    require(r2["status"]=="PASSED" and r2["checkpoint_sha256"]==SSDD_SHA and r2["test_evaluated"] is True,"SSDD test report differs")
    require(sha(SSTD_CK)==SSTD_SHA and sha(SSDD_CK)==SSDD_SHA,"Frozen checkpoint bytes differ")
    tests={}
    for domain,root in (("SSTD",SSTD_TEST),("SSDD",SSDD_TEST)):
        rr=t.rows(root/"test_manifest.csv")
        ni,nb=COUNTS[domain]
        require(len(rr)==ni and sum(int(r["instances"]) for r in rr)==nb,"Wrong held-out test counts")
        for r in rr:
            require(sha(root/r["image"])==r["image_sha256"] and sha(root/r["label"])==r["label_sha256"],"Test image/label changed")
        tests[domain]=(root,rr)
    return tests

def source_pools():
    # Original detector/SSL development pools (manual train+val, and accepted
    # pseudo-label views). The SSTD SSL pool is verified to be the manual train pool.
    from s2shipnet_stage1_architecture_v2.scripts.data import read_pool
    comp=t.js(SSTD_TRAIN/"completion.json")
    man=SSTD_TRAIN/"dataset_manifest.csv"
    require(comp["status"]=="PASSED" and comp["selected_epoch"]==32 and comp["epochs"]==300 and comp["test_evaluated"] is False and sha(man)==comp["dataset_manifest_sha256"],"SSTD E3 manifest differs")
    r=t.rows(man)
    require(Counter((x["split"],x["supervision"]) for x in r)=={("train","manual"):1604,("train","sgplg"):190,("val","manual"):149},"Unexpected SSTD development pool")
    pretrain=read_pool(ROOT,verify_hashes=True)
    require({sha(x["path"]) for x in pretrain}=={x["image_sha256"] for x in r if x["split"]=="train" and x["supervision"]=="manual"},"SSTD SSL pool differs")
    sstd_rows=r
    # Final SSDD pool is audited against the original split and released SGPLG manifest.
    final=ssdd.FINAL.parent/"final_dataset_manifest.csv"
    r=t.rows(final)
    require(Counter((x["split"],x["supervision"]) for x in r)=={("train","manual"):800,("train","sgplg"):192,("val","manual"):116},"Unexpected SSDD development pool")
    canonical=t.rows(ssdd.DATA/"dataset_manifest.csv")
    expect={(x["split"],x["image_sha256"],x["label_sha256"]) for x in canonical if x["split"] in ("train","val")}
    got={(x["split"],x["image_sha256"],x["label_sha256"]) for x in r if x["supervision"]=="manual"}
    require(expect==got,"SSDD final manual pool differs")
    _,pseudo=unique_completion(ssdd.PROPOSED/"sgplg")
    require(pseudo["status"]=="PASSED" and pseudo["campaign_protocol_sha256"]==ssdd.PROPOSED_SHA,"SSDD SGPLG provenance differs")
    pm=ROOT/pseudo["manifest"]
    require(sha(pm)==pseudo["manifest_sha256"],"SSDD approved pseudo-label manifest changed")
    expected_pseudo={(x["image_sha256"],x["label_sha256"]) for x in t.rows(pm)}
    require(expected_pseudo=={(x["image_sha256"],x["label_sha256"]) for x in r if x["supervision"]=="sgplg"},"SSDD final pseudo pool differs")
    pools={}
    for domain,rr in (("SSTD",sstd_rows),("SSDD",r)):
        pool=[]
        for x in rr:
            p=(ROOT/x["image"]).resolve();l=(ROOT/x["label"]).resolve()
            require(sha(p)==x["image_sha256"] and sha(l)==x["label_sha256"],"Source development image/label changed")
            pool.append({"path":rel(p),"image_sha256":x["image_sha256"],"split":x["split"],"supervision":x["supervision"]})
        require(len({x["path"] for x in pool})==len(pool),"Repeated source development path")
        pools[domain]=pool
    return pools

def image_signature(p):
    """Exact grayscale pixel identity + normalized 64x64 thumbnail and dHash."""
    import numpy as np
    from PIL import Image
    with Image.open(p) as im:
        gray=im.convert("L");size=gray.size
        exact=hashlib.sha256(str(size).encode()+gray.tobytes()).hexdigest()
        thumb=np.asarray(gray.resize((64,64),Image.Resampling.BILINEAR),dtype=np.int16)
        dh=np.asarray(gray.resize((9,8),Image.Resampling.BILINEAR))
        h=int.from_bytes(np.packbits((dh[:,1:]>dh[:,:-1]).ravel()).tobytes(),"big")
    return exact,h,thumb,size

def screen(run,pools,tests):
    import numpy as np
    cache={}
    def signature(p):
        p=str(Path(p).resolve())
        if p not in cache:cache[p]=image_signature(p)
        return cache[p]
    pairs=[];counts={}
    for src,target in (("SSTD","SSDD"),("SSDD","SSTD")):
        test_root,rows=tests[target]
        dev=pools[src]
        print("CROSS-DATASET IMAGE SCREEN:",src,"development",len(dev),"vs",target,"test",len(rows),flush=True)
        ss=[(a,signature(ROOT/a["path"])) for a in dev]
        tt=[(b,signature(test_root/b["image"])) for b in rows]
        checked=0
        for a,(ap,ah,at,az) in ss:
            for b,(bp,bh,bt,bz) in tt:
                checked+=1
                exact=a["image_sha256"]==b["image_sha256"] or ap==bp
                distance=(ah^bh).bit_count()
                if not exact and distance>4:continue
                mae=float(np.abs(at-bt).mean())
                if exact or mae<=1.5:
                    pairs.append({"direction":src+"_to_"+target,"source_image":a["path"],
                        "source_split":a["split"],"target_image":rel(test_root/b["image"]),
                        "source_sha256":a["image_sha256"],"target_sha256":b["image_sha256"],
                        "exact_file_or_grayscale_pixel_match":exact,"dhash_hamming":distance,"thumbnail_mae":mae,
                        "source_size":str(az),"target_size":str(bz)})
        counts[src+"_to_"+target]=checked
        print("Checked",checked,"pairs",flush=True)
    audit={"status":"REVIEW_REQUIRED" if pairs else "PASSED_SCREEN","pair_counts":counts,
           "flagged_pairs":len(pairs),"pairs":pairs,
           "criterion":"Exact file/grayscale pixel match, or dHash distance <=4 and grayscale 64x64 thumbnail MAE <=1.5 across image sizes.",
           "limitation":"Screen cannot establish acquisition-level independence or rule out shifted/cropped, heavily transformed, multitemporal, or geographically overlapping scenes."}
    t.save(run/"cross_dataset_overlap_audit.json",audit)
    if pairs:t.csvout(run/"cross_dataset_overlap_candidates.csv",pairs)
    require(not pairs,"Cross-dataset overlap candidates detected. No cross-domain inference; inspect saved audit first.")
    print("CROSS-DATASET OVERLAP SCREEN PASSED",flush=True)
    return audit

def prepare():
    import yaml
    runtime=t.verify_runtime()
    tests=fixed_test()
    run=OUT/t.stamp();run.mkdir(parents=True,exist_ok=False)
    print("TABLE 10 RUN:",run,flush=True)
    try:
        shutil.copy2(SCRIPT,run/"evaluation_source.py")
        t.save(run/"runtime.json",runtime)
        pools=source_pools();t.save(run/"source_development_manifest.json",pools)
        screen(run,pools,tests)
        outputs=[]
        for src,target,ck,dig,ep in (("SSTD","SSDD",SSTD_CK,SSTD_SHA,32),("SSDD","SSTD",SSDD_CK,SSDD_SHA,45)):
            d=run/(src+"_to_"+target);d.mkdir()
            test_root,rr=tests[target]
            for kind in ("images","labels"):(d/"dataset/test"/kind).mkdir(parents=True)
            for r in rr:
                t.copy(test_root/r["image"],d/r["image"],r["image_sha256"])
                t.copy(test_root/r["label"],d/r["label"],r["label_sha256"])
            t.csvout(d/"test_manifest.csv",rr)
            # Schema requires train/val fields; neither is opened for testing.
            # Point them to the existing target-domain splits, not the source model's training data.
            base=t.CANON if target=="SSTD" else ssdd.DATA/"dataset"
            with (d/"data.yaml").open("x") as f:
                yaml.safe_dump({"path":str(d/"dataset"),"train":str(base/"train/images"),
                                "val":str(base/"val/images"),"test":"test/images","nc":1,"names":{0:"ship"}},f,sort_keys=False)
            outputs.append({"direction":d.name,"source":src,"target":target,"checkpoint":rel(ck),"checkpoint_sha256":dig,
                            "selected_epoch":ep,"images":COUNTS[target][0],"instances":COUNTS[target][1],
                            "test_manifest_sha256":sha(d/"test_manifest.csv"),"data_yaml_sha256":sha(d/"data.yaml")})
        t.save(run/"protocol.json",{"status":"FROZEN","source_sha256":sha(SCRIPT),"runtime":runtime,"settings":PROTOCOL,
            "source_development_manifest_sha256":sha(run/"source_development_manifest.json"),
            "cross_dataset_overlap_audit_sha256":sha(run/"cross_dataset_overlap_audit.json"),
            "directions":outputs,"selection":"Fixed highest-validation-mAP50 checkpoints before target test inference",
            "target_training":False,"target_adaptation":False,"test_selection":False})
        print("TABLE 10 PREPARATION PASSED: both directions frozen.",flush=True)
        return run
    except BaseException as exc:
        t.save(run/"preparation_failure.json",{"error":repr(exc),"traceback":traceback.format_exc()});raise

def check(run):
    require(run.parent==OUT.resolve(),"Wrong Table 10 evaluation run")
    p=t.js(run/"protocol.json")
    require(p["status"]=="FROZEN" and p["source_sha256"]==sha(SCRIPT) and p["settings"]==PROTOCOL and p["runtime"]==t.verify_runtime(),"Protocol/runtime changed")
    require(p["source_development_manifest_sha256"]==sha(run/"source_development_manifest.json") and p["cross_dataset_overlap_audit_sha256"]==sha(run/"cross_dataset_overlap_audit.json") and t.js(run/"cross_dataset_overlap_audit.json")["status"]=="PASSED_SCREEN","Overlap audit changed")
    require([d["direction"] for d in p["directions"]]==list(DIRECTIONS),"Direction mismatch")
    for m in p["directions"]:
        d=run/m["direction"];rr=t.rows(d/"test_manifest.csv")
        require(sha(d/"test_manifest.csv")==m["test_manifest_sha256"] and sha(d/"data.yaml")==m["data_yaml_sha256"],"Target manifest/YAML changed")
        require(sha(ROOT/m["checkpoint"])==m["checkpoint_sha256"],"Checkpoint changed")
        require(len(rr)==m["images"] and sum(int(x["instances"]) for x in rr)==m["instances"],"Wrong target test size")
        require({d/x["image"] for x in rr}==set(t.images(d/"dataset/test/images")) and
                {d/x["label"] for x in rr}==set((d/"dataset/test/labels").glob("*.txt")),"Target files changed")
        for x in rr:
            require(sha(d/x["image"])==x["image_sha256"] and sha(d/x["label"])==x["label_sha256"],"Target bytes changed")
    return p

def evaluate(run):
    import torch
    from ultralytics import YOLO
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    p=check(run)
    reports=[];errors=[]
    for m in p["directions"]:
        d=run/m["direction"]
        rr=t.rows(d/"test_manifest.csv")
        saved=list(d.glob("*/result.json"))
        require(len(saved)<=1,"Ambiguous successful test attempts")
        if saved:
            r=t.js(saved[0])
            require(r["status"]=="PASSED" and r["checkpoint_sha256"]==m["checkpoint_sha256"] and r["protocol_sha256"]==sha(run/"protocol.json") and sha(run/r["predictions"])==r["predictions_sha256"],"Prior cross-domain result changed")
            reports.append(r);continue
        a=d/t.stamp();a.mkdir();start=time.perf_counter()
        print("ZERO-SHOT CROSS-DATASET:",m["direction"],"epoch",m["selected_epoch"],flush=True)
        model=None
        try:
            t.seed()
            model=YOLO(str(ROOT/m["checkpoint"]))
            require(type(model.model) is E2DetectionModel and hasattr(model.model,"same_encoder") and hasattr(model.model,"ssa_blocks") and len(model.names)==1,"Wrong proposed architecture")
            observed={}
            def end(v):
                observed.update(seen=int(v.seen),split=str(v.args.split),dataset_length=len(v.dataloader.dataset))
                nt=getattr(v,"nt_per_class",None)
                if nt is None:nt=getattr(v.metrics,"nt_per_class",None)
                if nt is not None:observed["instances"]=int(sum(int(x) for x in nt))
            model.add_callback("on_val_end",end)
            result=model.val(data=str(d/"data.yaml"),project=str(a),name="evaluation",**PROTOCOL)
            require(observed.get("seen")==m["images"] and observed.get("dataset_length")==m["images"] and observed.get("split")=="test","Wrong test loader")
            if "instances" in observed:require(observed["instances"]==m["instances"],"Wrong instance count")
            x=result.results_dict
            pr,re=float(x["metrics/precision(B)"]),float(x["metrics/recall(B)"])
            metrics={"precision":pr,"recall":re,"f1":2*pr*re/(pr+re) if pr+re else 0.,
                     "map50":float(x["metrics/mAP50(B)"]),"map50_95":float(x["metrics/mAP50-95(B)"])}
            require(all(math.isfinite(v) and 0<=v<=1 for v in metrics.values()),"Invalid metrics")
            raw=a/"evaluation/predictions.json"
            if not raw.is_file():
                require(metrics["map50"]==0,"Positive AP without predictions")
                raw.parent.mkdir(parents=True,exist_ok=True);t.save(raw,[])
            pred=a/"predictions_original_xywh.json"
            t.save(pred,ssdd.canonical_predictions(t.js(raw),rr))
            r={**m,**metrics,"status":"PASSED","protocol_sha256":sha(run/"protocol.json"),"observed":observed,
               "predictions":str(pred.relative_to(run)),"predictions_sha256":sha(pred),
               "raw_predictions":str(raw.relative_to(run)),"raw_predictions_sha256":sha(raw),
               "test_evaluated":True,"training_performed":False,"target_adaptation":False,"seconds":time.perf_counter()-start}
            t.save(a/"result.json",r);reports.append(r);print(json.dumps(r,indent=2),flush=True)
            del result
        except Exception as exc:
            t.save(a/"failure.json",{"error":repr(exc),"traceback":traceback.format_exc()})
            print("FAILED (preserved):",m["direction"],repr(exc),flush=True);errors.append(m["direction"])
        finally:
            del model;gc.collect();torch.cuda.empty_cache()
    if reports:
        dest=run/("summary_"+t.stamp()+".csv")
        t.csvout(dest,[{"training_dataset":r["source"],"testing_dataset":r["target"],"selected_epoch":r["selected_epoch"],
                        "images":r["images"],"instances":r["instances"],**{k+"_pct":f"{100*r[k]:.4f}" for k in KEYS},
                        "checkpoint_sha256":r["checkpoint_sha256"],"predictions":r["predictions"]} for r in reports])
        print("\nTABLE 10 INDEPENDENT CROSS-DATASET RESULTS (percent)\nTrain | Test | Epoch | P | R | F1 | mAP50 | mAP50:95")
        for r in reports:print(r["source"],r["target"],r["selected_epoch"],*[f"{100*r[k]:.2f}" for k in KEYS],flush=True)
        print("SUMMARY:",dest,flush=True)
    require(len(reports)==2,"Incomplete Table 10: "+str(errors))
    if not (run/"completion.json").exists():t.save(run/"completion.json",{"status":"PASSED","directions":2,"protocol_sha256":sha(run/"protocol.json"),"training_performed":False})
    print("TABLE 10 INDEPENDENT CROSS-DATASET COMPLETE:",run,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("all","prepare","evaluate"),default="all",nargs="?")
    parser.add_argument("--run",type=Path)
    a=parser.parse_args()
    if a.mode in ("all","prepare"):
        run=prepare()
        if a.mode=="all":evaluate(run)
    else:
        require(a.run is not None,"--run required")
        evaluate((ROOT/a.run).resolve())

if __name__=="__main__":main()
