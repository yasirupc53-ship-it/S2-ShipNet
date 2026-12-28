import csv
import re
from pathlib import Path
from PIL import Image

root = Path(r"C:\PythonProjects\S2-ShipNet-Code\datasets\stage2_synthetic_sar\pilot_review\pilot_shortlist")
image_dir = root / "images"
csv_path = root / "pilot_12_selection.csv"

with open(csv_path, newline="", encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

images = list(image_dir.glob("*.png"))

csv_ids = [r["template_id"] for r in records]
image_ids = []

print("\n========== TEMPLATE INTEGRITY AUDIT ==========")

for p in images:
    match = re.search(r"(T\d{5})", p.stem)
    if not match:
        print("INVALID FILENAME:", p.name)
        continue

    tid = match.group(1)
    image_ids.append(tid)

    try:
        with Image.open(p) as im:
            im.verify()

        with Image.open(p) as im:
            print(f"{tid}: {im.size[0]}x{im.size[1]} | {im.mode} | VALID")

    except Exception as e:
        print(f"{tid}: IMAGE ERROR: {e}")

print("\nCSV records:", len(csv_ids))
print("PNG files:", len(image_ids))
print("Unique CSV IDs:", len(set(csv_ids)))
print("Unique PNG IDs:", len(set(image_ids)))

print("\nMissing PNG IDs:", sorted(set(csv_ids) - set(image_ids)))
print("Unexpected PNG IDs:", sorted(set(image_ids) - set(csv_ids)))

if (len(csv_ids) == 12 and len(image_ids) == 12
    and len(set(csv_ids)) == 12
    and set(csv_ids) == set(image_ids)):
    print("\nTEMPLATE ID MATCH: PASSED")
else:
    print("\nTEMPLATE ID MATCH: FAILED")

print("\n========== AUDIT FINISHED ==========")
