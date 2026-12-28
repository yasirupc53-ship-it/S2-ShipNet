from pathlib import Path
import csv, hashlib
from collections import defaultdict

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

manifest = ROOT / "datasets/manifests/ship_template_manifest.csv"
split = ROOT / "datasets/final_dataset_972_split/split_manifest.csv"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

with open(split, newline="", encoding="utf-8-sig") as f:
    split_rows = list(csv.DictReader(f))

with open(manifest, newline="", encoding="utf-8-sig") as f:
    templates = list(csv.DictReader(f))

train_hashes = set()
for row in split_rows:
    if row["partition"] == "train":
        p = ROOT / "datasets/final_dataset_972_split/train/images" / row["image"]
        if p.is_file():
            train_hashes.add(sha256(p))

template_parents = {}
for row in templates:
    template_parents[row["parent_image"]] = row["parent_sha256"]

matched = [
    name for name, digest in template_parents.items()
    if digest in train_hashes
]

unmatched = [
    name for name, digest in template_parents.items()
    if digest not in train_hashes
]

print("\n===== SHA256 SOURCE VERIFICATION =====")
print("Unique template parents:", len(template_parents))
print("Exact matches in authoritative training images:", len(matched))
print("No exact training-image match:", len(unmatched))
print("Validation/test used for matching: NO")
print("Original files modified: NO")

print("\nUnmatched parent examples:", unmatched[:15])
