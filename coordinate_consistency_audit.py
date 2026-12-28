from pathlib import Path
import csv
import math

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MANIFEST = ROOT / "datasets/manifests/ship_template_manifest.csv"

LABEL_DIR = ROOT / "datasets/imported_sstd/train/labels"

OUT = ROOT / "results/template_quality_inspection_v3/coordinate_consistency_audit_v1"

OUT.mkdir(parents=True, exist_ok=False)

TOL = 0.00001

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

manifest = read_csv(MANIFEST)

results = []

for i, r in enumerate(manifest, 1):

    label_path = LABEL_DIR / r["source_label"]
    status = "PASS"
    notes = []

    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
        line_no = int(r["source_line"])

        if not 1 <= line_no <= len(lines):
            raise ValueError("Source line missing")

        values = lines[line_no - 1].split()

        if len(values) < 5:
            raise ValueError("Invalid YOLO label format")

        cls, xc, yc, w, h = map(float, values[:5])

        cl = int(r["crop_left"])
        ct = int(r["crop_top"])
        cr = int(r["crop_right"])
        cb = int(r["crop_bottom"])

        cw = cr - cl
        ch = cb - ct

        expected = [
            (xc * 640 - cl) / cw,
            (yc * 640 - ct) / ch,
            (w * 640) / cw,
            (h * 640) / ch
        ]

        actual = [
            float(r["ship_center_x_local"]),
            float(r["ship_center_y_local"]),
            float(r["ship_width_local"]),
            float(r["ship_height_local"])
        ]

        errors = [
            abs(a - b) for a, b in zip(expected, actual)
        ]

        if max(errors) > TOL:
            status = "MISMATCH"
            notes.append(
                "Maximum coordinate difference: "
                + str(max(errors))
            )

        if int(cls) != int(float(r["class_id"])):
            status = "CLASS_MISMATCH"
            notes.append("Class ID mismatch")

    except Exception as e:
        status = "ERROR"
        notes.append(str(e))
        errors = [None] * 4

    results.append({
        "template_id": r["template_id"],
        "source_label": r["source_label"],
        "source_line": r["source_line"],
        "status": status,
        "center_x_error": errors[0],
        "center_y_error": errors[1],
        "width_error": errors[2],
        "height_error": errors[3],
        "notes": "; ".join(notes)
    })

    if i % 100 == 0:
        print(f"Checked {i}/{len(manifest)}")

report = OUT / "coordinate_consistency_report_826.csv"

with report.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

from collections import Counter

counts = Counter(r["status"] for r in results)

print("\n===== COORDINATE CONSISTENCY SUMMARY =====")
print("Total templates:", len(results))

for status, count in counts.items():
    print(status, ":", count)

print("\nReport:", report)
print("Original labels modified: NO")
print("Original manifest modified: NO")
