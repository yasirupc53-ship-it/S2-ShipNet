#!/usr/bin/env python3
"""S2-ShipNet E3: train the verified E2 architecture on manual labels plus
the locked SGPLG pseudo-label release. No original data/checkpoint is modified.
Run pilot first, then full with --pilot-run. Never use the E2 teacher as init.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import traceback
import uuid

DATASET = Path("datasets/s2shipnet_final_v2")
E2_PACKAGE = Path("s2shipnet_stage2_e2_v1")
E2_PILOT = Path("results/stage2_e2_v1/pilot/20261226T032525918157Z_22f7662b")
E2_FULL = Path("results/stage2_e2_v1/full/20261226T033031021745Z_0e98b88f")
INITIAL_SHA = "419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6"
ARCH_SHA = "e5c63c91047f143251b5c80ec7b5c9550715f0a3c9525568469d9d60c8eaa853"
TEACHER = E2_FULL / "selected_map50/20261226T064636434618Z/best_map50_epoch035.pt"
TEACHER_SHA = "ce4edbbf19f66e6841b2d20fe2e5b800a732e649a9940fcd8c9700f5c39e4a3b"
GENERATION = Path("results/stage2_e3_v1/sgplg_pilot/20261226T070158127754Z_060eefd3")
EVALUATION = GENERATION / "evaluation/20261226T070425890282Z_219c6778"
APPROVED_SHA = "50c30a3918cf06cbf650894ba3f0d52aa73ffd6f4e8882e5decb1dbdc1081550"
OUT = Path("results/stage2_e3_v1")
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
COUNTS = {"manual_train":1604, "pseudo_train":190, "train":1794, "val":149, "test":147}


def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def js(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8]


def files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]


def write_csv(path, rows):
    require(rows,"Empty manifest")
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copy_verified(src, dst, digest):
    require(not dst.exists(),f"Destination exists: {dst}")
    shutil.copy2(src,dst)
    require(sha(dst)==digest,f"Copy hash mismatch: {dst}")


def count_labels(path):
    n=0
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields=line.split()
        require(len(fields)==5,f"Invalid label: {path}")
        c,x,y,w,h=map(float,fields)
        require(all(math.isfinite(v) for v in (c,x,y,w,h)),f"Nonfinite label: {path}")
        require(c==0 and 0<w<=1 and 0<h<=1 and 0<=x<=1 and 0<=y<=1,
                f"Invalid class/box: {path}")
        require(min(x-w/2,y-h/2)>=-1e-5 and max(x+w/2,y+h/2)<=1+1e-5,
                f"Out-of-bounds box: {path}")
        n+=1
    return n


def approved_inputs(root, provenance):
    gen=root/GENERATION
    ev=root/EVALUATION
    report=js(ev/"evaluation_report.json")
    gr=js(gen/"generation_report.json")
    require(gr["status"]=="PASSED" and report["status"]=="PASSED"
            and report["pseudo_labels_released"] is True,"SGPLG quality gate not passed")
    require(gr["views"]==256 and gr["calibration"]==64 and gr["diagnostic"]==192,
            "Unexpected pilot partitions")
    require(gr["teacher_sha256"]==TEACHER_SHA and sha(root/TEACHER)==TEACHER_SHA,
            "E2 teacher changed")
    require(gr["manifest_sha256"]==sha(gen/"generation_manifest.json"),"Generation manifest changed")
    require(gr["source_sha256"]==sha(gen/"generation_source.py"),"Generation source changed")
    require(gr["original_provenance_sha256"]==sha(gen/"base_provenance.json")
            and js(gen/"base_provenance.json")==provenance,"Base dataset/encoder provenance changed")
    require(report["generated_views_are_independent_acquisitions"] is False
            and report["training_pool_diagnostic_only"] is True,"Unexpected diagnostic scope")
    for selected in ("selected_calibration","selected_diagnostic"):
        q=report[selected]
        require(q["precision"]>=0.85 and q["recall"]>=0.80 and q["iou"]==0.5
                and q["teacher_confidence"]==0.35 and q["min_region_support"]==0.005,
                f"Changed quality thresholds: {selected}")
    manifest=ev/"approved_pseudo_manifest.csv"
    require((root/report["approved_manifest"]).resolve()==manifest.resolve()
            and sha(manifest)==report["approved_manifest_sha256"]==APPROVED_SHA,
            "Approved release hash mismatch")
    generated={x["view_path"]:x for x in js(gen/"generation_manifest.json")}
    approved=read_csv(manifest)
    require(len(approved)==report["released_views"]==190,"Pseudo-view count differs")
    require(sum(int(r["num_pseudo_boxes"]) for r in approved)==report["released_boxes"]==2195,
            "Pseudo-box count differs")
    seen=set()
    parent_seen=set()
    base_hashes={sha(p) for split in ("train","val","test") for p in files(root/DATASET/split/"images")}
    for row in approved:
        item=generated[row["image"]]
        require(item["partition"]=="diagnostic","Only diagnostic views may enter E3")
        img=(root/row["image"]).resolve()
        lab=(root/row["label"]).resolve()
        parent=(root/item["parent_path"]).resolve()
        require(img.parent==(gen/"views/images").resolve() and lab.parent==(ev/"pseudo_labels").resolve()
                and parent.parent==(root/DATASET/"train/images").resolve(),"Invalid source paths")
        require(img.stem==lab.stem and row["parent_record_id"]==item["parent_record_id"],"Lineage mismatch")
        require(sha(img)==row["image_sha256"]==item["view_sha256"]
                and sha(lab)==row["label_sha256"]
                and sha(parent)==row["parent_sha256"]==item["parent_sha256"],"Release hash mismatch")
        require(row["image_sha256"] not in base_hashes|seen and row["parent_sha256"] not in parent_seen,
                "Duplicate generated image or parent")
        seen.add(row["image_sha256"])
        parent_seen.add(row["parent_sha256"])
        from PIL import Image
        with Image.open(img) as a, Image.open(parent) as b:
            require(a.size==b.size,"Pseudo-view geometry differs from training parent")
        require(count_labels(lab)==int(row["num_pseudo_boxes"])>0,"Invalid pseudo-label count")
    return approved, report


def make_dataset(root, run, approved):
    # Isolate copies from the original dataset; Ultralytics caches can be created
    # inside this overlay without rewriting original annotation or cache files.
    overlay=run/"dataset"
    rows=[]
    for split in ("train","val"):
        (overlay/split/"images").mkdir(parents=True,exist_ok=False)
        (overlay/split/"labels").mkdir(parents=True,exist_ok=False)
        source=root/DATASET/split
        for img in files(source/"images"):
            lab=source/"labels"/(img.stem+".txt")
            dst=overlay/split/"images"/img.name
            dst_lab=overlay/split/"labels"/lab.name
            image_hash,label_hash=sha(img),sha(lab)
            copy_verified(img,dst,image_hash)
            copy_verified(lab,dst_lab,label_hash)
            rows.append({"split":split,"supervision":"manual","image":str(dst.relative_to(root)),
                         "label":str(dst_lab.relative_to(root)),"image_sha256":image_hash,
                         "label_sha256":label_hash,"source_image":str(img.relative_to(root)),
                         "source_label":str(lab.relative_to(root)),"parent_sha256":"",
                         "pseudo_boxes":0})
    for row in approved:
        img=root/row["image"];lab=root/row["label"]
        dst=overlay/"train/images"/img.name
        dst_lab=overlay/"train/labels"/lab.name
        copy_verified(img,dst,row["image_sha256"])
        copy_verified(lab,dst_lab,row["label_sha256"])
        rows.append({"split":"train","supervision":"sgplg","image":str(dst.relative_to(root)),
                     "label":str(dst_lab.relative_to(root)),"image_sha256":row["image_sha256"],
                     "label_sha256":row["label_sha256"],"source_image":row["image"],
                     "source_label":row["label"],"parent_sha256":row["parent_sha256"],
                     "pseudo_boxes":row["num_pseudo_boxes"]})
    manifest=run/"dataset_manifest.csv"
    write_csv(manifest,rows)
    return overlay,manifest


def audit_dataset(root, overlay, rows):
    counts={"manual_train":0,"pseudo_train":0,"train":0,"val":0,"test":147}
    images=set()
    paths={"train":set(),"val":set()}
    labels={"train":set(),"val":set()}
    for row in rows:
        split=row["split"]
        require(split in paths and row["supervision"] in ("manual","sgplg"),"Invalid overlay row")
        p=(root/row["image"]).resolve()
        l=(root/row["label"]).resolve()
        require(p.parent==(overlay/split/"images").resolve() and l.parent==(overlay/split/"labels").resolve()
                and p.stem==l.stem,"Overlay file location mismatch")
        require(p not in paths[split] and l not in labels[split] and row["image_sha256"] not in images,
                "Duplicate overlay record")
        require(sha(p)==sha(root/row["source_image"])==row["image_sha256"]
                and sha(l)==sha(root/row["source_label"])==row["label_sha256"],"Overlay/source hash changed")
        paths[split].add(p);labels[split].add(l);images.add(row["image_sha256"])
        counts[split]+=1
        if split=="train":
            counts["manual_train" if row["supervision"]=="manual" else "pseudo_train"]+=1
        else:
            require(row["supervision"]=="manual","Validation may not contain pseudo-labels")
    require(counts==COUNTS,f"Wrong overlay counts: {counts}")
    for split in paths:
        require(set(p.resolve() for p in files(overlay/split/"images"))==paths[split],"Unexpected overlay images")
        require(set(p.resolve() for p in (overlay/split/"labels").glob("*.txt"))==labels[split],"Unexpected overlay labels")
    require(sum(int(r["pseudo_boxes"]) for r in rows)==2195,"Wrong pseudo-box total")
    return paths


def train(root, mode, pilot_run):
    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO
    from s2shipnet_stage2_e1_v1.scripts.common import verify_inputs, load_encoder_export
    from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
    from s2shipnet_stage2_e2_v1.models.e2 import E2DetectionModel
    from s2shipnet_stage2_e2_v1.scripts.trainer import E2Trainer
    from s2shipnet_stage2_e2_v1.scripts.run_e2 import PROTOCOL_KEYS, differences, source_hash, yaml_read
    from s2shipnet_stage1_architecture_v2.scripts.common import save_runtime

    run=root/OUT/mode/stamp()
    run.mkdir(parents=True,exist_ok=False)
    print(f"E3 {mode.upper()} RUN: {run}",flush=True)
    try:
        require(torch.__version__=="2.7.1+cu128" and torch.cuda.is_available(),"Verified PyTorch/CUDA required")
        require(ultralytics.__version__=="8.4.257","Verified Ultralytics required")
        source_sha=sha(Path(__file__).resolve())
        e2_sha=source_hash()
        require(sha(root/E2_PACKAGE/"models/e2.py")==ARCH_SHA,"E2 architecture changed")
        for ref in (E2_PILOT,E2_FULL):
            completion=js(root/ref/"completion.json")
            require(completion["status"]=="PASSED" and completion["source_sha256"]==e2_sha,
                    "Verified E2 source changed or run incomplete")
        save_runtime(run)
        _,provenance=verify_inputs(root)
        require(provenance["initial_yolo_sha256"]==INITIAL_SHA,"Original weights changed")
        save(run/"base_provenance.json",provenance)
        approved,quality=approved_inputs(root,provenance)
        print("E3 pseudo-label release and original input provenance: PASSED",flush=True)
        quality_sha=sha(root/EVALUATION/"evaluation_report.json")
        save(run/"sgplg_link.json",{"generation":str(GENERATION),"evaluation":str(EVALUATION),
            "quality_report_sha256":quality_sha,"approved_manifest_sha256":APPROVED_SHA,
            "teacher_sha256":TEACHER_SHA,"teacher_used_only_for_pseudo_labels":True,
            "generated_views_are_independent_acquisitions":False,
            "teacher_only_diagnostic":quality["teacher_only_diagnostic"],
            "sgplg_diagnostic":quality["selected_diagnostic"]})
        shutil.copy2(root/EVALUATION/"evaluation_report.json",run/"sgplg_evaluation_report.json")
        shutil.copy2(root/EVALUATION/"approved_pseudo_manifest.csv",run/"approved_pseudo_manifest.csv")
        shutil.copy2(Path(__file__).resolve(),run/"training_source.py")
        shutil.copy2(root/GENERATION/"generation_source.py",run/"sgplg_generation_source.py")
        shutil.copytree(root/E2_PACKAGE,run/"e2_source_snapshot",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        if mode=="pilot":
            overlay,manifest=make_dataset(root,run,approved)
        else:
            require(pilot_run is not None,"Pass the successful five-epoch pilot using --pilot-run")
            pilot=(root/pilot_run).resolve()
            require(pilot.parent==(root/OUT/"pilot").resolve(),"Invalid E3 pilot directory")
            pc=js(pilot/"completion.json")
            require(pc["status"]=="PASSED" and pc["epochs"]==5 and pc["source_sha256"]==source_sha
                    and pc["e2_source_sha256"]==e2_sha and pc["quality_report_sha256"]==quality_sha
                    and pc["approved_manifest_sha256"]==APPROVED_SHA,"Pilot verification mismatch")
            overlay=pilot/"dataset";pilot_manifest=pilot/"dataset_manifest.csv"
            require(sha(pilot_manifest)==pc["dataset_manifest_sha256"],"Pilot dataset manifest changed")
            manifest=run/"dataset_manifest.csv"
            copy_verified(pilot_manifest,manifest,pc["dataset_manifest_sha256"])
            save(run/"pilot_link.json",{"path":str(pilot),"completion_sha256":sha(pilot/"completion.json")})
        rows=read_csv(manifest)
        expected_paths=audit_dataset(root,overlay,rows)
        dataset_sha=sha(manifest)
        save(run/"dataset_audit.json",{"status":"PASSED","counts":COUNTS,"pseudo_boxes":2195,
             "dataset_manifest_sha256":dataset_sha,"overlay":str(overlay),"original_dataset_unchanged":True,
             "test_images_used_for_training_or_inference":False})
        print("E3 dataset audit PASSED:",COUNTS,flush=True)
        ref=root/(E2_PILOT if mode=="pilot" else E2_FULL)
        initial=ref/"initial_weights.pt"
        require(sha(initial)==INITIAL_SHA,"Wrong YOLO initialization")
        copy_verified(initial,run/"initial_weights.pt",INITIAL_SHA)
        data=yaml_read(ref/"data.yaml")
        require(len(data["names"])==1,"Expected single ship class")
        data.update({"path":str(overlay),"train":"train/images","val":"val/images",
                     "test":str(root/DATASET/"test/images")})
        with (run/"data.yaml").open("x",encoding="utf-8") as f:
            yaml.safe_dump(data,f,sort_keys=False)
        config=js(ref/"requested_config.json")
        require(not set(config)&{"model","data","project","name","trainer","cfg","exist_ok"},
                "Unexpected path override in verified E2 config")
        epochs=5 if mode=="pilot" else 300
        require(config["epochs"]==epochs and config["save_period"]==1
                and config["batch"]==4 and config["imgsz"]==1024 and config["seed"]==42
                and config["optimizer"]=="AdamW" and config["lr0"]==0.001,
                "E2 protocol no longer matches expected settings")
        if mode=="full":
            require(config["patience"]==0,"300-epoch training must not stop early")
        require(not config.get("resume",False),"Never resume from teacher or pilot")
        save(run/"requested_config.json",config)
        shutil.copy2(ref/"training/args.yaml",run/"reference_e2_args.yaml")
        expected=yaml_read(ref/"training/args.yaml")
        model=YOLO(str(run/"initial_weights.pt"))

        def check_optimizer(trainer):
            m=trainer.model
            require(type(m) is E2DetectionModel,"Trainer failed to create verified architecture")
            assert_encoder_exact(m,load_encoder_export(root))
            require(sum(p.numel() for p in m.parameters())==4918204 and m.e2_matched_yolo_tensors==685,
                    "E2 parameter count or YOLO transfer changed")
            ids={id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
            groups={}
            for prefix in ("same_encoder.","same_fusions.","ssa_blocks."):
                branch=[(n,p) for n,p in m.named_parameters() if n.startswith(prefix)]
                require(branch and all(p.requires_grad and id(p) in ids for n,p in branch),
                        f"Optimizer branch missing: {prefix}")
                groups[prefix]=sum(p.numel() for n,p in branch)
            mixes=[b.mix_logit.sigmoid().detach().item() for b in m.ssa_blocks]
            require(len(mixes)==3 and all(abs(x-0.02)<1e-5 for x in mixes),"SSA gates not fresh")
            ds=trainer.train_loader.dataset
            actual_paths={Path(p).resolve() for p in ds.im_files}
            require(len(ds.im_files)==1794 and actual_paths==expected_paths["train"],
                    "Loaded training images differ from audited dataset")
            pseudo_counts={str((root/r["image"]).resolve()):int(r["pseudo_boxes"]) for r in rows
                           if r["supervision"]=="sgplg"}
            loaded={str(Path(r["im_file"]).resolve()):len(r["cls"]) for r in ds.labels}
            require(all(loaded.get(p)==n for p,n in pseudo_counts.items()),
                    "Pseudo-label annotations loaded incorrectly")
            val_loader=getattr(trainer,"test_loader",None)
            if val_loader is not None:
                require({Path(p).resolve() for p in val_loader.dataset.im_files}==expected_paths["val"],
                        "Loaded validation images differ from audited dataset")
            save(run/"optimizer_verification.json",{"status":"PASSED","same_encoder_exact":True,
                 "initial_yolo_matched_tensors":685,"total_parameters_unfused":4918204,
                 "initial_ssa_mix":mixes,"branch_parameters":groups,"loaded_train_images":len(ds.im_files),
                 "loaded_pseudo_images":len(pseudo_counts),"loaded_pseudo_boxes":sum(pseudo_counts.values())})
            print("E3 OPTIMIZER, EXACT INITIALIZATION, AND TRAIN DATA VERIFICATION PASSED",flush=True)

        model.add_callback("on_train_start",check_optimizer)
        model.train(trainer=E2Trainer,data=str(run/"data.yaml"),project=str(run),
                    name="training",exist_ok=False,**config)
        training=run/"training"
        actual=yaml_read(training/"args.yaml")
        diff=differences(expected,actual,PROTOCOL_KEYS)
        save(run/"protocol_comparison.json",{"status":"PASSED" if not diff else "DIFFERENT","differences":diff,
             "planned_difference":"E3 adds 190 SGPLG photometric training views; E2 architecture and other training settings unchanged"})
        require(not diff,f"Resolved E3 protocol differs from E2: {diff}")
        require(js(run/"optimizer_verification.json")["status"]=="PASSED","Optimizer check missing")
        audit_dataset(root,overlay,rows)
        require(sha(manifest)==dataset_sha,"Dataset manifest changed during training")
        metrics=read_csv(training/"results.csv")
        require(len(metrics)==epochs and int(float(metrics[-1]["epoch"]))==epochs,"Training incomplete")
        weights=sorted((training/"weights").glob("epoch*.pt"))
        require(len(weights)==epochs,"Missing per-epoch checkpoints")
        best=max(metrics,key=lambda r:float(r["metrics/mAP50(B)"]))
        epoch=int(float(best["epoch"]))
        selected=training/"weights"/f"epoch{epoch-1}.pt"
        checkpoint=torch.load(selected,map_location="cpu",weights_only=False)
        selected_model=checkpoint.get("ema")
        if selected_model is None: selected_model=checkpoint.get("model")
        require(checkpoint["epoch"]==epoch-1 and type(selected_model) is E2DetectionModel
                and hasattr(selected_model,"ssa_blocks"),"Selected checkpoint metadata/architecture mismatch")
        chosen=run/"selected_map50"/stamp()
        chosen.mkdir(parents=True,exist_ok=False)
        target=chosen/f"best_map50_epoch{epoch:03d}.pt"
        digest=sha(selected)
        copy_verified(selected,target,digest)
        p,r=float(best["metrics/precision(B)"]),float(best["metrics/recall(B)"])
        selection={"model":"E3_YOLOv12n_SAME_SSA_SGPLG","training_epochs":epochs,
                   "selection_metric":"validation mAP50","selected_epoch":epoch,"precision":p,"recall":r,
                   "f1":2*p*r/(p+r) if p+r else 0.0,"map50":float(best["metrics/mAP50(B)"]),
                   "map50_95":float(best["metrics/mAP50-95(B)"]),
                   "selected_ssa_mix":[b.mix_logit.float().sigmoid().item() for b in selected_model.ssa_blocks],
                   "manual_train_images":1604,"pseudo_train_images":190,"pseudo_train_boxes":2195,
                   "sha256":digest,"checkpoint":str(target),"test_evaluated":False}
        save(chosen/"selection_report.json",selection)
        save(run/"completion.json",{"status":"PASSED","mode":mode,"epochs":epochs,
             "source_sha256":source_sha,"e2_source_sha256":e2_sha,"quality_report_sha256":quality_sha,
             "approved_manifest_sha256":APPROVED_SHA,"dataset_manifest_sha256":dataset_sha,
             "selected_epoch":epoch,"best_validation_map50":selection["map50"],"best_epoch_row":best,
             "periodic_checkpoints":len(weights),"selection_report":str(chosen/"selection_report.json"),
             "test_evaluated":False})
        print(f"E3 {mode.upper()} COMPLETED: {run}",flush=True)
        print(json.dumps(selection,indent=2),flush=True)
        if mode=="pilot":
            print(f"Next: python {Path(__file__).name} full --pilot-run {run.relative_to(root)}",flush=True)
    except BaseException as e:
        save(run/"training_failure.json",{"status":"FAILED","error":repr(e),"traceback":traceback.format_exc()})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["pilot","full"])
    p.add_argument("--pilot-run",type=Path)
    a=p.parse_args()
    if a.mode=="full" and a.pilot_run is None:
        p.error("--pilot-run is required for full")
    root=Path.cwd().resolve()
    require((root/DATASET/"train/images").is_dir(),"Run from S2-ShipNet-Code")
    train(root,a.mode,a.pilot_run)


if __name__=="__main__":
    main()
