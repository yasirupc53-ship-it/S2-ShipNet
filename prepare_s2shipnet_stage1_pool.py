from pathlib import Path
import csv
import hashlib
import json
from PIL import Image

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
REAL_ROOT = ROOT / "datasets" / "final_dataset_972_split"
SYN_ROOT = ROOT / "datasets" / "synthetic_928_v1"
OUT = ROOT / "datasets" / "stage1_pretraining_1900_v1"

REAL_EXPECTED = {"train": 676, "val": 149, "test": 147}
SYN_EXPECTED = {"pilot": 20, "batch_908": 908}
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

def fail(message):
    raise RuntimeError(message)

def images_in(folder):
    if not folder.is_dir():
        fail(f"Missing directory: {folder}")
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTS)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def verify_image(path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.size, im.mode
    except Exception as exc:
        fail(f"Unreadable image {path}: {exc}")

def main():
    if OUT.exists() and any(OUT.iterdir()):
        fail(f"Output exists and is non-empty; refusing to overwrite: {OUT}")

    records = []
    real_hashes = {}
    synthetic_hashes = {}

    # Use the complete 972-image real dataset, preserving split provenance.
    for split, expected in REAL_EXPECTED.items():
        image_dir = REAL_ROOT / split / "images"
        files = images_in(image_dir)
        if len(files) != expected:
            fail(f"Real {split}: expected {expected}, found {len(files)}")

        label_dir = REAL_ROOT / split / "labels"
        if not label_dir.is_dir():
            fail(f"Missing labels directory: {label_dir}")
        label_stems = {p.stem for p in label_dir.glob("*.txt")}
        if label_stems != {p.stem for p in files}:
            fail(f"Real {split}: image/label stem mismatch")

        for p in files:
            size, mode = verify_image(p)
            digest = sha256(p)
            if digest in real_hashes:
                fail(f"Duplicate real image content: {p} and {real_hashes[digest]}")
            real_hashes[digest] = p
            records.append({
                "record_id": f"REAL_{split.upper()}_{p.stem}",
                "source_type": "real",
                "source_batch": "final_dataset_972_split",
                "source_split": split,
                "image_path": str(p),
                "sha256": digest,
                "width": size[0],
                "height": size[1],
                "mode": mode,
                "label_path": str(label_dir / f"{p.stem}.txt"),
                "label_used_for_stage1": "NO"
            })

    # Use the full 928 synthetic images, training-only provenance.
    for batch, expected in SYN_EXPECTED.items():
        image_dir = SYN_ROOT / batch / "images"
        label_dir = SYN_ROOT / batch / "labels"
        files = images_in(image_dir)
        labels = sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        if len(files) != expected or len(labels) != expected:
            fail(f"Synthetic {batch}: expected {expected} image/label pairs; "
                 f"found {len(files)}/{len(labels)}")
        if {p.stem for p in files} != {p.stem for p in labels}:
            fail(f"Synthetic {batch}: image/label stem mismatch")

        for p in files:
            size, mode = verify_image(p)
            digest = sha256(p)
            if digest in synthetic_hashes:
                fail(f"Duplicate synthetic image content: {p} and {synthetic_hashes[digest]}")
            synthetic_hashes[digest] = p
            records.append({
                "record_id": f"SYN_{batch.upper()}_{p.stem}",
                "source_type": "synthetic",
                "source_batch": batch,
                "source_split": "train",
                "image_path": str(p),
                "sha256": digest,
                "width": size[0],
                "height": size[1],
                "mode": mode,
                "label_path": str(label_dir / f"{p.stem}.txt"),
                "label_used_for_stage1": "NO"
            })

    if len(records) != 1900:
        fail(f"Expected exactly 1900 records, found {len(records)}")

    # Stage 1 is intentionally transductive if all 972 real images are used.
    # Keep split provenance explicit for disclosure and later evaluation.
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = OUT / "stage1_pretraining_manifest_1900.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    counts = {
        "real_train": sum(r["source_type"] == "real" and r["source_split"] == "train" for r in records),
        "real_val": sum(r["source_type"] == "real" and r["source_split"] == "val" for r in records),
        "real_test": sum(r["source_type"] == "real" and r["source_split"] == "test" for r in records),
        "synthetic": sum(r["source_type"] == "synthetic" for r in records)
    }
    report = {
        "status": "PASSED",
        "stage": "Stage 1 self-supervised pretraining pool",
        "total_images": len(records),
        "counts": counts,
        "real_image_hash_duplicates": 0,
        "synthetic_image_hash_duplicates": 0,
        "labels_consumed_by_stage1": False,
        "real_validation_and_test_images_in_pretraining": True,
        "evaluation_protocol_note": (
            "Using all 972 real images for Stage 1 pretraining includes images "
            "later assigned to validation and test. This is a transductive "
            "pretraining protocol and must be disclosed; it is not strict "
            "inductive/leakage-free evaluation."
        ),
        "source_datasets_modified": False,
        "manifest": str(manifest)
    }
    report_path = OUT / "stage1_pretraining_pool_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===== STAGE 1 PRETRAINING POOL =====")
    print("Status: PASSED")
    print("Real train:", counts["real_train"])
    print("Real validation:", counts["real_val"])
    print("Real test:", counts["real_test"])
    print("Synthetic:", counts["synthetic"])
    print("Total:", len(records))
    print("Labels used for Stage 1: NO")
    print("Protocol: TRANSDUCTIVE (disclose in paper)")
    print("Source datasets modified: NO")
    print("Manifest:", manifest)
    print("Report:", report_path)

if __name__ == "__main__":
    main()
