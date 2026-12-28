from pathlib import Path
import csv
import hashlib
import json
import math
from PIL import Image

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
BATCHES = [
    ROOT / "datasets/synthetic_928_v1/pilot",
    ROOT / "datasets/synthetic_928_v1/batch_908",
]
EXPECTED = {"pilot": 20, "batch_908": 908}
errors = []
all_hashes = {}
total_images = 0
total_labels = 0
total_boxes = 0
batch_results = []

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

for batch in BATCHES:
    name = batch.name
    images_dir = batch / "images"
    labels_dir = batch / "labels"
    manifest_path = batch / "manifests" / "augmentation_manifest.csv"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        errors.append(f"{name}: missing images or labels directory")
        continue
    if not manifest_path.is_file():
        errors.append(f"{name}: missing augmentation manifest")
        continue

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".png"
    )
    labels = sorted(labels_dir.glob("*.txt"))
    expected = EXPECTED[name]

    if len(images) != expected:
        errors.append(f"{name}: expected {expected} images, found {len(images)}")
    if len(labels) != expected:
        errors.append(f"{name}: expected {expected} labels, found {len(labels)}")

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}
    for stem in sorted(image_stems - label_stems):
        errors.append(f"{name}: missing label for {stem}")
    for stem in sorted(label_stems - image_stems):
        errors.append(f"{name}: label without image {stem}")

    with manifest_path.open("r", newline="", encoding="utf-8-sig") as f:
        manifest_rows = list(csv.DictReader(f))
    if len(manifest_rows) != expected:
        errors.append(f"{name}: manifest rows {len(manifest_rows)}, expected {expected}")

    manifest_names = {Path(r["image"]).name for r in manifest_rows if r.get("image")}
    for img in images:
        if img.name not in manifest_names:
            errors.append(f"{name}: image absent from manifest: {img.name}")

    batch_hashes = set()
    batch_boxes = 0

    for img in images:
        digest = sha256(img)
        if digest in batch_hashes:
            errors.append(f"{name}: duplicate image within batch: {img.name}")
        batch_hashes.add(digest)

        if digest in all_hashes:
            errors.append(
                f"CROSS-BATCH DUPLICATE: {img.name} matches {all_hashes[digest]}"
            )
        else:
            all_hashes[digest] = f"{name}/{img.name}"

        label = labels_dir / f"{img.stem}.txt"
        if not label.exists():
            continue

        try:
            with Image.open(img) as im:
                width, height = im.size
                im.verify()
        except Exception as exc:
            errors.append(f"{name}: unreadable image {img.name}: {exc}")
            continue

        for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError("expected 5 YOLO fields")
                cls, cx, cy, bw, bh = map(float, parts)
                if not all(math.isfinite(v) for v in (cls, cx, cy, bw, bh)):
                    raise ValueError("non-finite value")
                if cls != 0:
                    raise ValueError("class id is not 0")
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    raise ValueError("invalid normalized box")
                if cx - bw / 2 < 0 or cy - bh / 2 < 0 or cx + bw / 2 > 1 or cy + bh / 2 > 1:
                    raise ValueError("box extends beyond image")
                batch_boxes += 1
            except Exception as exc:
                errors.append(f"{name}/{img.name}:{line_no}: {exc}")

    # Verify provenance refers only to the authoritative training directory.
    for row in manifest_rows:
        source = Path(row.get("source_image", ""))
        try:
            source_resolved = source.resolve()
            train_root = (ROOT / "datasets/final_dataset_972_split/train/images").resolve()
            source_resolved.relative_to(train_root)
        except Exception:
            errors.append(
                f"{name}: source is not under authoritative train/images: "
                f"{row.get('source_image')}"
            )

    total_images += len(images)
    total_labels += len(labels)
    total_boxes += batch_boxes
    batch_results.append({
        "batch": name,
        "images": len(images),
        "labels": len(labels),
        "manifest_rows": len(manifest_rows),
        "valid_boxes": batch_boxes,
        "unique_hashes": len(batch_hashes),
    })

passed = (
    total_images == 928
    and total_labels == 928
    and len(all_hashes) == 928
    and not errors
)

report = {
    "audit": "S2-ShipNet synthetic 928 consolidation pre-check",
    "status": "PASSED" if passed else "FAILED",
    "total_images": total_images,
    "total_labels": total_labels,
    "unique_image_hashes": len(all_hashes),
    "total_valid_boxes": total_boxes,
    "batches": batch_results,
    "errors": errors,
    "validation_test_used_for_generation": False,
    "original_dataset_modified": False,
    "note": "This checks file integrity, labels, manifests and source split lineage; it does not establish visual realism or accuracy improvement."
}
out = ROOT / "results/synthetic_928_v1/quality_reports"
out.mkdir(parents=True, exist_ok=True)
report_path = out / "synthetic_928_preconsolidation_audit.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n===== SYNTHETIC 928 PRE-CONSOLIDATION AUDIT =====")
print("Images:", total_images)
print("Labels:", total_labels)
print("Unique image hashes:", len(all_hashes))
print("Valid bounding boxes:", total_boxes)
for row in batch_results:
    print(row)
print("Errors:", len(errors))
for error in errors[:100]:
    print(" -", error)
print("AUDIT:", report["status"])
print("Report:", report_path)
print("Original dataset modified: NO")
