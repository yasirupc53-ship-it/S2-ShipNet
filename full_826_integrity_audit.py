from pathlib import Path
import csv
import hashlib
from collections import Counter

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MANIFEST = ROOT / "datasets/manifests/ship_template_manifest.csv"

OUT = ROOT / "results/template_quality_inspection_v3/full_826_integrity_audit_v1"

OUT.mkdir(parents=True, exist_ok=False)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = read_csv(MANIFEST)

image_index = {}
for base in [ROOT / "datasets"]:
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".tif", ".tiff"
        }:
            if "results" not in p.parts and ".venv" not in p.parts:
                image_index.setdefault(p.name.casefold(), []).append(p)

rows = []
ids = [r["template_id"] for r in manifest]

for i, r in enumerate(manifest, 1):
    tid = r["template_id"]

    template_matches = image_index.get(
        Path(r["template_file"]).name.casefold(), []
    )

    parent_matches = image_index.get(
        Path(r["parent_image"]).name.casefold(), []
    )

    template_path = (
        template_matches[0] if len(template_matches) == 1 else None
    )

    parent_path = None
    expected_hash = r["parent_sha256"].strip().lower()

    for candidate in parent_matches:
        if sha256(candidate).lower() == expected_hash:
            if parent_path is not None:
                parent_path = None
                break
            parent_path = candidate

    label_path = (
        ROOT / "datasets/imported_sstd/train/labels" /
        r["source_label"]
    )

    label_status = "MISSING"
    box_status = "NOT_CHECKED"

    if label_path.exists():
        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        line_no = int(r["source_line"])

        if 1 <= line_no <= len(lines):
            values = lines[line_no-1].split()

            try:
                if len(values) >= 5:
                    cls, xc, yc, w, h = map(float, values[:5])

                    valid = (
                        0 <= xc <= 1 and
                        0 <= yc <= 1 and
                        0 < w <= 1 and
                        0 < h <= 1 and
                        xc-w/2 >= -1e-6 and
                        yc-h/2 >= -1e-6 and
                        xc+w/2 <= 1+1e-6 and
                        yc+h/2 <= 1+1e-6
                    )

                    label_status = "LINE_FOUND"
                    box_status = "VALID" if valid else "INVALID"
                else:
                    label_status = "INVALID_FORMAT"
            except ValueError:
                label_status = "INVALID_NUMERIC_VALUES"
        else:
            label_status = "LINE_OUT_OF_RANGE"

    rows.append({
        "template_id": tid,
        "template_file": r["template_file"],
        "template_match_count": len(template_matches),
        "template_status": (
            "UNIQUE" if len(template_matches) == 1
            else "MISSING" if not template_matches
            else "MULTIPLE"
        ),
        "parent_image": r["parent_image"],
        "parent_hash_status": (
            "EXACT_HASH_UNIQUE" if parent_path else "NOT_UNIQUELY_VERIFIED"
        ),
        "verified_parent_path": str(parent_path) if parent_path else "",
        "label_file": str(label_path),
        "label_status": label_status,
        "bbox_status": box_status
    })

    if i % 100 == 0:
        print(f"Processed {i}/{len(manifest)} templates")

report = OUT / "full_826_integrity_report.csv"

with report.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== FULL AUDIT SUMMARY ==========")
print("Manifest records:", len(manifest))
print("Unique template IDs:", len(set(ids)))
print("Template files uniquely found:",
      sum(r["template_status"] == "UNIQUE" for r in rows))
print("Parent hashes uniquely verified:",
      sum(r["parent_hash_status"] == "EXACT_HASH_UNIQUE" for r in rows))
print("Label lines found:",
      sum(r["label_status"] == "LINE_FOUND" for r in rows))
print("Valid bounding boxes:",
      sum(r["bbox_status"] == "VALID" for r in rows))
print("Invalid bounding boxes:",
      sum(r["bbox_status"] == "INVALID" for r in rows))
print("\nREPORT:", report)
print("Original files modified: NO")
