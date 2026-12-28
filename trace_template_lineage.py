from pathlib import Path
import csv, hashlib

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

templates = read_csv(ROOT / "datasets/manifests/ship_template_manifest.csv")
splits = read_csv(ROOT / "datasets/final_dataset_972_split/split_manifest.csv")

sources = {
    "IMPORTED_SSTD_TRAIN":
        ROOT / "datasets/imported_sstd/train/images",
    "FINAL_TRAIN":
        ROOT / "datasets/final_dataset_972_split/train/images",
    "FINAL_VAL":
        ROOT / "datasets/final_dataset_972_split/val/images",
    "FINAL_TEST":
        ROOT / "datasets/final_dataset_972_split/test/images",
    "FINAL_MASTER":
        ROOT / "datasets/final_dataset_972/images",
}

indexes = {}

for name, folder in sources.items():
    index = {}
    if folder.exists():
        for p in folder.iterdir():
            if p.is_file():
                index.setdefault(sha(p), []).append(p.name)
    indexes[name] = index

print("\n===== TEMPLATE HASH LINEAGE =====")

results = {}

for name, index in indexes.items():
    matches = 0
    for t in templates:
        digest = t.get("parent_sha256", "")
        if digest and digest in index:
            matches += 1
    results[name] = matches
    print(f"{name}: {matches}/52")

print("\n===== SOURCE FILE CHECK =====")
for name, folder in sources.items():
    print(name, "EXISTS" if folder.exists() else "MISSING")

print("\n===== SPLIT COUNTS =====")
for part in ("train", "val", "test"):
    print(part, sum(r["partition"] == part for r in splits))

print("\nOriginal files modified: NO")
