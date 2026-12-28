"""Frozen input run paths and provenance checks."""
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import shutil
import uuid

PACKAGE = Path(__file__).resolve().parents[1]
STAGE1 = Path("results/stage1_v2/full/20261225T102914Z_e98aef48")
TRANSFER = Path("results/stage2_v1/transfer_verification/20261225T163234Z_7c82a66c/transfer_report.json")
PILOT = Path("results/baseline_yolo12n/pilot/20261225T170625Z")
BASELINE = Path("results/baseline_yolo12n/full/20261225T171119290442245Z")
SELECTED = BASELINE / "selected_map50/20261225T232216583743Z/best_map50_epoch034.pt"
ENCODER_SHA = "d796efda7119e2b402f0ead46e6656433177efcb5e033eb1392a0a8fc23ea68a"
CHECKPOINT_SHA = "6177eb5c7b23273ee24c741c844ae83baf246054bf98ae0c41a9da93bcc7f9a5"
E0_SHA = "c8bc0d97e531876cc8713b8c04229eff4d21c31a1fff406b512817511b4d6a14"


def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def js(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def source_digest():
    h = hashlib.sha256()
    for p in sorted(list(PACKAGE.rglob("*.py"))+list(PACKAGE.rglob("*.json"))):
        h.update(p.relative_to(PACKAGE).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def new_run(root, kind):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    run = root / "results/stage2_e1_v1" / kind / stamp
    run.mkdir(parents=True, exist_ok=False)
    shutil.copytree(PACKAGE,run/"source_snapshot",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    return run


def verify_inputs(root):
    from s2shipnet_stage1_architecture_v2.scripts.data import read_pool, MANIFEST
    from s2shipnet_stage2_v1.scripts.provenance import audit_run
    from s2shipnet_stage2_v1.tests.verify_transfer import package_hash
    prov = audit_run(root, root/STAGE1, ENCODER_SHA, CHECKPOINT_SHA)
    report = js(root/TRANSFER)
    require(report["status"] == "PASSED" and report["provenance"] == prov and
            report["stage2_source_sha256"] == package_hash(),
            "Stage 1 / transfer provenance changed")
    require(sha(root/SELECTED)==E0_SHA,"Selected E0 checkpoint hash changed")
    w1,w2 = root/PILOT/"initial_weights.pt",root/BASELINE/"initial_weights.pt"
    require(sha(w1)==sha(w2),"Pilot and full E0 initialization differ")
    records = read_pool(root, verify_hashes=True)
    dataset = root/"datasets/s2shipnet_final_v2"
    exts={".png",".jpg",".jpeg",".tif",".tiff"}
    hashes={}
    for split,n in (("train",1604),("val",149),("test",147)):
        images=sorted(p for p in (dataset/split/"images").iterdir() if p.is_file() and p.suffix.lower() in exts)
        require(len(images)==n,f"Wrong {split} image count: {len(images)}")
        hashes[split]={sha(p) for p in images}
        require(len(hashes[split])==n,f"Duplicate {split} images")
        if split!="test":
            for p in images:
                require((dataset/split/"labels"/(p.stem+".txt")).is_file(),f"Missing label: {p}")
    require(hashes["train"]=={sha(r["path"]) for r in records},"Detection training pool differs from Stage 1")
    require(not any(hashes[a]&hashes[b] for a,b in (("train","val"),("train","test"),("val","test"))),"Cross-split exact duplicates")
    return records, {"stage1":prov,"transfer_sha256":sha(root/TRANSFER),
            "initial_yolo_sha256":sha(w1),"selected_e0_sha256":E0_SHA,
            "counts":{k:len(v) for k,v in hashes.items()},
            "manifest_sha256":sha(root/MANIFEST),"source_sha256":source_digest()}


def load_encoder_export(root):
    import torch
    p=root/STAGE1/"encoder_final.pt"
    require(sha(p)==ENCODER_SHA,"Wrong pretrained encoder hash")
    return torch.load(p,map_location="cpu",weights_only=True)
