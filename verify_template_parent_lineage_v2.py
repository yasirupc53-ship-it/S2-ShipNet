from pathlib import Path
import csv
from collections import Counter, defaultdict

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

counts = Counter()
template_counts = Counter()
problems = []

for t in templates:
    source = Path(t["parent_image"]).stem
    partitions = source_map.get(source, set())

    if len(partitions) != 1:
        problems.append((source, sorted(partitions)))
        continue

    partition = next(iter(partitions))
    counts[partition] += 1
    template_counts[source] += 1

print("\n===== PARENT LINEAGE VERIFICATION =====")
print("Template records:", len(templates))
print("Training templates:", counts["train"])
print("Validation templates:", counts["val"])
print("Testing templates:", counts["test"])
print("Unknown/ambiguous:", len(problems))

print("\nTemplates by parent:")
for parent, count in sorted(template_counts.items()):
    print(parent, count)

print("\nProblems:", problems[:20])
print("Original files modified: NO")
