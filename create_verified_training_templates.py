from pathlib import Path
import csv
from collections import defaultdict

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

generation = load(ROOT / "datasets/final_dataset_972/manifests/generation_manifest.csv")
parents = load(ROOT / "datasets/final_dataset_972_split/parent_partition.csv")
templates = load(ROOT / "datasets/manifests/ship_template_manifest.csv")

parent_split = {r["parent"]: r["partition"] for r in parents}
source_map = defaultdict(set)

for r in generation:
    source = Path(r["source"]).stem
    source_map[source].add(parent_split.get(r["parent"], "UNKNOWN"))

eligible = []
excluded = []
errors = []

for t in templates:
    source = Path(t["parent_image"]).stem
    partitions = source_map.get(source, set())

    if len(partitions) != 1:
        errors.append((source, sorted(partitions)))
        continue

    partition = next(iter(partitions))

    if partition == "train":
        eligible.append(t)
    else:
        excluded.append(t)

if errors:
    raise RuntimeError(f"Ambiguous parent lineage: {errors[:10]}")

if len(eligible) != 615 or len(excluded) != 211:
    raise RuntimeError(
        f"Unexpected counts: eligible={len(eligible)}, excluded={len(excluded)}"
    )

out = ROOT / "datasets/stage2_synthetic_sar/training_templates_verified_v1.csv"
out.parent.mkdir(parents=True, exist_ok=True)

with open(out, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=templates[0].keys())
    writer.writeheader()
    writer.writerows(eligible)

print("TRAINING TEMPLATE MANIFEST CREATED")
print("Eligible templates:", len(eligible))
print("Excluded templates:", len(excluded))
print("Output:", out)
print("Original templates modified: NO")
print("Original dataset modified: NO")
