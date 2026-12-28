from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

manifest = pd.read_csv(
    ROOT / "datasets/manifests/ship_template_manifest.csv"
)

ids = ["T00165", "T00276", "T00330", "T00470", "T00487"]

IMAGE_DIR = ROOT / "datasets/imported_sstd/train/images"
LABEL_DIR = ROOT / "datasets/imported_sstd/train/labels"

print("=" * 75)
print("ORIGINAL LABEL AND IMAGE VERIFICATION")
print("=" * 75)

for _, row in manifest[manifest.template_id.isin(ids)].iterrows():

    label_path = LABEL_DIR / row["source_label"]
    image_path = IMAGE_DIR / row["parent_image"]

    print(f"\nTEMPLATE: {row['template_id']}")
    print("Parent:", row["parent_image"])
    print("Label:", label_path)

    if not label_path.exists():
        print("ERROR: Original label file not found")
        continue

    lines = label_path.read_text(encoding="utf-8").splitlines()
    line_no = int(row["source_line"])

    if not (1 <= line_no <= len(lines)):
        print("ERROR: Source line outside label file")
        continue

    raw = lines[line_no - 1]
    print("Original label line:", raw)

    values = raw.split()

    if len(values) >= 5:
        cls, xc, yc, w, h = map(float, values[:5])
        print("Class:", cls)
        print("Normalized box:", xc, yc, w, h)

    if image_path.exists():
        with Image.open(image_path) as im:
            print("Parent image dimensions:", im.size)
    else:
        print("Parent image not found:", image_path)

print("\nORIGINAL FILES WERE ONLY READ, NOT MODIFIED.")
