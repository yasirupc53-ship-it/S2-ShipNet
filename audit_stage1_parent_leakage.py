from pathlib import Path
import re
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

manifest = ROOT / "datasets/manifests/stage1_selected_278_manifest.csv"
split_root = ROOT / "datasets/imported_sstd"

if not manifest.exists():
    raise RuntimeError("Selected manifest not found. Run selection script first.")

def stems(folder):
    return {p.stem for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in
            {".png", ".jpg", ".jpeg", ".tif", ".tiff"}}

split_sets = {}
for split in ("train", "val", "test"):
    folder = split_root / split / "images"
    if not folder.exists():
        raise RuntimeError(f"Missing authoritative split: {folder}")
    split_sets[split] = stems(folder)

with manifest.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

results = []
for row in rows:
    match = re.match(r"mr_\d+_(.+)_(512|768|896|1024)\.png$",
                     row["image"])
    if not match:
        raise RuntimeError(f"Unexpected filename: {row['image']}")
    parent = match.group(1)

    memberships = [s for s, names in split_sets.items()
                   if parent in names]

    results.append((row["image"], parent, memberships))

print("Selected variants:", len(rows))
for split in ("train", "val", "test"):
    print(split, "variants:",
          sum(split in x[2] for x in results))

unknown = [x for x in results if not x[2]]
print("Unknown parents:", len(unknown))
print("Validation/test leakage:",
      sum(bool(set(x[2]) & {"val", "test"}) for x in results))

for x in results:
    if set(x[2]) & {"val", "test"} or not x[2]:
        print("REVIEW:", x)
