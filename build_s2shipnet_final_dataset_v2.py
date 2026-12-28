from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys
from PIL import Image

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
ORIGINAL = ROOT / "datasets" / "final_dataset_972_split"
SYNTHETIC = ROOT / "datasets" / "synthetic_928_v1"
OUT = ROOT / "datasets" / "s2shipnet_final_v2"

EXPECTED = {
    "train": 676,
    "val": 149,
    "test": 147,
}
EXPECTED_SYNTHETIC = {
    "pilot": 20,
    "batch_908": 908,
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def fail(message):
    raise RuntimeError(message)

def list_images(folder):
    if not folder.is_dir():
        fail(f"Missing directory: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )

def list_labels(folder):
    if not folder.is_dir():
        fail(f"Missing directory: {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt")

def validate_pair_dirs(split_name, split_root, expected_count):
    images = list_images(split_root / "images")
    labels = list_labels(split_root / "labels")
    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    if len(images) != expected_count:
        fail(f"{split_name}: expected {expected_count} images, found {len(images)}")
    if len(labels) != expected_count:
        fail(f"{split_name}: expected {expected_count} labels, found {len(labels)}")
    if image_stems != label_stems:
        fail(
            f"{split_name}: image-label stem mismatch; "
            f"images without labels={sorted(image_stems-label_stems)[:10]}, "
            f"labels without images={sorted(label_stems-image_stems)[:10]}"
        )
    return images, labels

def validate_yolo_label(path):
    count = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            fail(f"Malformed label {path}:{line_no}; expected 5 fields")
        try:
            cls, cx, cy, w, h = map(float, parts)
        except ValueError:
            fail(f"Non-numeric label {path}:{line_no}")
        if not all(map(lambda v: v == v and abs(v) != float("inf"), (cls,cx,cy,w,h))):
            fail(f"Non-finite label {path}:{line_no}")
        if cls != 0:
            fail(f"Unexpected class {cls} in {path}:{line_no}")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            fail(f"Out-of-range box in {path}:{line_no}")
        eps = 1e-7
        if cx - w/2 < -eps or cy - h/2 < -eps or cx + w/2 > 1+eps or cy + h/2 > 1+eps:
            fail(f"Box outside image in {path}:{line_no}")
        count += 1
    return count

def copy_pair(image, label, out_images, out_labels, new_stem):
    new_image = out_images / f"{new_stem}{image.suffix.lower()}"
    new_label = out_labels / f"{new_stem}.txt"
    if new_image.exists() or new_label.exists():
        fail(f"Refusing to overwrite destination: {new_stem}")
    shutil.copy2(image, new_image)
    shutil.copy2(label, new_label)
    return new_image, new_label

def main():
    if not ORIGINAL.is_dir():
        fail(f"Original split dataset not found: {ORIGINAL}")
    if not SYNTHETIC.is_dir():
        fail(f"Synthetic dataset not found: {SYNTHETIC}")
    if OUT.exists() and any(OUT.iterdir()):
        fail(f"Output already exists and is non-empty; refusing to overwrite: {OUT}")

    # Preflight all original splits before creating output.
    original_data = {}
    for split, count in EXPECTED.items():
        original_data[split] = validate_pair_dirs(split, ORIGINAL / split, count)

    # Preflight synthetic batches and require their completed audit report.
    audit_path = ROOT / "results" / "synthetic_928_v1" / "quality_reports" / "synthetic_928_preconsolidation_audit.json"
    if not audit_path.is_file():
        fail(f"Missing synthetic audit report: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASSED" or audit.get("total_images") != 928 or audit.get("total_labels") != 928:
        fail("Synthetic audit report does not confirm 928 images/labels with PASSED status.")

    synthetic_data = {}
    for batch_name, expected in EXPECTED_SYNTHETIC.items():
        batch_root = SYNTHETIC / batch_name
        images = list_images(batch_root / "images")
        labels = list_labels(batch_root / "labels")
        if len(images) != expected or len(labels) != expected:
            fail(f"{batch_name}: expected {expected} images and labels; found {len(images)} and {len(labels)}")
        if {p.stem for p in images} != {p.stem for p in labels}:
            fail(f"{batch_name}: image-label stem mismatch")
        manifest = batch_root / "manifests" / "augmentation_manifest.csv"
        if not manifest.is_file():
            fail(f"Missing synthetic manifest: {manifest}")
        with manifest.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected:
            fail(f"{batch_name}: expected {expected} manifest rows, found {len(rows)}")
        synthetic_data[batch_name] = (images, labels, rows)

    # Ensure all labels are valid before copying anything.
    for split, (images, labels) in original_data.items():
        label_by_stem = {p.stem: p for p in labels}
        for image in images:
            validate_yolo_label(label_by_stem[image.stem])

    for batch_name, (images, labels, rows) in synthetic_data.items():
        label_by_stem = {p.stem: p for p in labels}
        for image in images:
            validate_yolo_label(label_by_stem[image.stem])

    # Create a new independent dataset tree. Originals and synthetic sources remain untouched.
    for split in ("train", "val", "test"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)

    combined_rows = []
    split_counts = {}

    # Copy original train/val/test files, preserving their original basenames.
    for split, (images, labels) in original_data.items():
        label_by_stem = {p.stem: p for p in labels}
        for image in images:
            dst_img, dst_lab = copy_pair(
                image, label_by_stem[image.stem],
                OUT / split / "images", OUT / split / "labels",
                f"orig_{image.stem}"
            )
            combined_rows.append({
                "split": split,
                "kind": "original",
                "image": str(dst_img),
                "label": str(dst_lab),
                "source_image": str(image),
                "source_label": str(label_by_stem[image.stem]),
                "source_sha256": sha256(image),
                "output_sha256": sha256(dst_img),
                "number_of_boxes": validate_yolo_label(dst_lab),
            })
        split_counts[split] = len(images)

    # Add only synthetic images to training.
    for batch_name, (images, labels, rows) in synthetic_data.items():
        label_by_stem = {p.stem: p for p in labels}
        for image in images:
            new_stem = f"syn_{batch_name}_{image.stem}"
            dst_img, dst_lab = copy_pair(
                image, label_by_stem[image.stem],
                OUT / "train" / "images", OUT / "train" / "labels",
                new_stem
            )
            combined_rows.append({
                "split": "train",
                "kind": "synthetic",
                "image": str(dst_img),
                "label": str(dst_lab),
                "source_image": str(image),
                "source_label": str(label_by_stem[image.stem]),
                "source_sha256": sha256(image),
                "output_sha256": sha256(dst_img),
                "number_of_boxes": validate_yolo_label(dst_lab),
                "synthetic_batch": batch_name,
            })

    split_counts["train"] += 928

    # Final independent verification of destination contents and hashes.
    final_summary = {}
    for split, expected in {"train":1604, "val":149, "test":147}.items():
        images = list_images(OUT / split / "images")
        labels = list_labels(OUT / split / "labels")
        if len(images) != expected or len(labels) != expected:
            fail(f"Final {split}: expected {expected} image/label pairs, got {len(images)}/{len(labels)}")
        if {p.stem for p in images} != {p.stem for p in labels}:
            fail(f"Final {split}: image-label mismatch")
        final_summary[split] = {"images":len(images), "labels":len(labels)}

    # Dataset YAML uses paths relative to the YAML file.
    yaml_text = (
        "path: .\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: ship\n"
    )
    (OUT / "s2shipnet.yaml").write_text(yaml_text, encoding="utf-8")

    manifest_path = OUT / "manifests" / "final_dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = sorted({key for row in combined_rows for key in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(combined_rows)

    report = {
        "dataset": "S2-ShipNet final v2",
        "status": "PASSED",
        "split_counts": final_summary,
        "total_images": sum(v["images"] for v in final_summary.values()),
        "total_labels": sum(v["labels"] for v in final_summary.values()),
        "synthetic_images_added_to_training_only": 928,
        "validation_test_synthetic_images": 0,
        "original_source_dataset_modified": False,
        "synthetic_source_batches_modified": False,
        "output": str(OUT),
        "yaml": str(OUT / "s2shipnet.yaml"),
        "manifest": str(manifest_path),
    }
    report_path = OUT / "manifests" / "consolidation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===== S2-SHIPNET FINAL DATASET =====")
    print("Status: PASSED")
    print("Train images/labels: 1604 / 1604")
    print("Validation images/labels: 149 / 149")
    print("Test images/labels: 147 / 147")
    print("Total images/labels: 1900 / 1900")
    print("Synthetic added to training only: 928")
    print("Original dataset modified: NO")
    print("Synthetic source batches modified: NO")
    print("Output:", OUT)
    print("Dataset YAML:", OUT / "s2shipnet.yaml")
    print("Manifest:", manifest_path)
    print("Report:", report_path)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nCONSOLIDATION ABORTED:", exc)
        print("No source files were modified. Check output directory before retrying.")
        sys.exit(1)
