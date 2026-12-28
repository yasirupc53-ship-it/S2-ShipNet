from pathlib import Path
from PIL import Image
import numpy as np
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
SPLIT = ROOT / "datasets/final_dataset_972_split"
OUT = ROOT / "results/template_quality_inspection_v3/near_duplicate_audit_v1"

OUT.mkdir(parents=True, exist_ok=False)

def dhash(path):
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.int16)

    bits = a[:, 1:] > a[:, :-1]
    return sum(
        int(v) << i
        for i, v in enumerate(bits.flatten())
    )

def distance(a, b):
    return (a ^ b).bit_count()

files = {}
hashes = {}

for split in ["train", "val", "test"]:
    folder = SPLIT / split / "images"
    files[split] = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif"}
    )

    for p in files[split]:
        hashes[(split, p.name)] = dhash(p)

print("Images indexed:", len(hashes))

results = []

pairs = [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]

for first, second in pairs:
    count = 0

    for a in files[first]:
        ha = hashes[(first, a.name)]

        for b in files[second]:
            hb = hashes[(second, b.name)]
            d = distance(ha, hb)

            if d <= 5:
                results.append({
                    "split_a": first,
                    "image_a": a.name,
                    "split_b": second,
                    "image_b": b.name,
                    "dhash_distance": d,
                    "status": "VISUAL_REVIEW_CANDIDATE"
                })
                count += 1

    print(f"{first} vs {second}: {count} candidates")

report = OUT / "near_duplicate_candidates.csv"

with report.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split_a", "image_a", "split_b",
            "image_b", "dhash_distance", "status"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print("\nTOTAL CANDIDATE PAIRS:", len(results))
print("REPORT:", report)
print("Original images modified: NO")
