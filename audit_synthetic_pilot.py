from pathlib import Path
from PIL import Image
import hashlib
import math
import json

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
BASE = ROOT / "datasets" / "synthetic_928_v1" / "pilot"
IMAGES = BASE / "images"
LABELS = BASE / "labels"
REPORT_DIR = BASE / "manifests"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

errors = []
image_files = sorted(
    p for p in IMAGES.iterdir()
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
) if IMAGES.exists() else []

label_files = {
    p.stem: p for p in LABELS.iterdir()
    if p.is_file() and p.suffix.lower() == ".txt"
} if LABELS.exists() else {}

hashes = set()
duplicate_images = []
total_boxes = 0
empty_label_files = 0
image_records = []

for image_path in image_files:
    label_path = label_files.get(image_path.stem)

    if label_path is None:
        errors.append(f"MISSING LABEL: {image_path.name}")
        continue

    try:
        with Image.open(image_path) as im:
            width, height = im.size
            im.verify()
    except Exception as exc:
        errors.append(f"UNREADABLE IMAGE: {image_path.name}: {exc}")
        continue

    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if digest in hashes:
        duplicate_images.append(image_path.name)
    hashes.add(digest)

    lines = [
        line.strip() for line in label_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not lines:
        empty_label_files += 1

    box_count = 0
    for line_no, line in enumerate(lines, 1):
        try:
            parts = line.split()
            if len(parts) != 5:
                raise ValueError("expected exactly 5 YOLO values")

            cls, cx, cy, bw, bh = map(float, parts)

            if not all(math.isfinite(v) for v in (cls, cx, cy, bw, bh)):
                raise ValueError("non-finite numeric value")
            if cls != 0:
                raise ValueError(f"unexpected class id {cls}")
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                raise ValueError("normalized box value outside valid range")

            # Confirm the box has a non-zero intersection with the image.
            if (cx - bw / 2) < 0 or (cy - bh / 2) < 0 or (cx + bw / 2) > 1 or (cy + bh / 2) > 1:
                raise ValueError("box extends beyond image boundary")

            box_count += 1
            total_boxes += 1

        except Exception as exc:
            errors.append(f"{image_path.name}:{line_no}: {exc}")

    image_records.append({
        "image": image_path.name,
        "width": width,
        "height": height,
        "boxes": box_count,
        "label": label_path.name,
        "sha256": digest,
    })

if duplicate_images:
    for name in duplicate_images:
        errors.append(f"EXACT DUPLICATE IMAGE: {name}")

# Also flag label files that do not have a corresponding image.
image_stems = {p.stem for p in image_files}
for stem, label_path in label_files.items():
    if stem not in image_stems:
        errors.append(f"LABEL WITHOUT IMAGE: {label_path.name}")

expected_count = 20
passed = len(image_files) == expected_count and not errors

report = {
    "audit": "S2-ShipNet pilot synthetic dataset audit",
    "image_count": len(image_files),
    "label_file_count": len(label_files),
    "unique_image_hashes": len(hashes),
    "total_valid_boxes": total_boxes,
    "empty_label_files": empty_label_files,
    "duplicate_images": duplicate_images,
    "errors": errors,
    "status": "PASSED" if passed else "FAILED",
    "original_dataset_modified": False,
    "validation_test_used": False,
    "images": image_records,
}
report_path = REPORT_DIR / "pilot_20_audit_report.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n===== S2-SHIPNET PILOT AUDIT =====")
print("Images:", len(image_files))
print("Label files:", len(label_files))
print("Unique image hashes:", len(hashes))
print("Valid bounding boxes:", total_boxes)
print("Empty label files:", empty_label_files)
print("Errors:", len(errors))
for item in errors:
    print(" -", item)
print("AUDIT:", report["status"])
print("Report:", report_path)
print("Original dataset modified: NO")
print("Validation/test used: NO")
