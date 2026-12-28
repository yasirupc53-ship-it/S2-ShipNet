from pathlib import Path
import csv
import hashlib
from collections import Counter, defaultdict

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
DATA = ROOT / "datasets/final_dataset_972"
SPLIT = ROOT / "datasets/final_dataset_972_split"

OUT = ROOT / "results/template_quality_inspection_v3/leakage_audit_v1"
OUT.mkdir(parents=True, exist_ok=False)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

split_rows = read_csv(SPLIT / "split_manifest.csv")
parent_rows = read_csv(SPLIT / "parent_partition.csv")
generation = read_csv(DATA / "manifests/generation_manifest.csv")

parent_map = {r["parent"]: r["partition"] for r in parent_rows}
generation_map = {r["id"]: r for r in generation}

checks = []
def record(name, passed, detail):
    checks.append({
        "check": name,
        "result": "PASS" if passed else "FAIL",
        "details": detail
    })
    print(("PASS" if passed else "FAIL"), "|", name, "|", detail)

print("\n===== BASIC COUNTS =====")
print("Split records:", len(split_rows))
print("Parent records:", len(parent_rows))
print("Generation records:", len(generation))

# 1. Unique IDs
ids = [r["id"] for r in split_rows]
record("Unique split IDs", len(ids) == len(set(ids)), str(len(set(ids))))

# 2. Parent assignments
bad_parent = []
for r in split_rows:
    expected = parent_map.get(r["parent"])
    if expected != r["partition"]:
        bad_parent.append(r["id"])

record(
    "Parent partition consistency",
    not bad_parent,
    f"Mismatches: {len(bad_parent)}"
)

# 3. Parent overlap
parent_sets = defaultdict(set)
for r in split_rows:
    parent_sets[r["partition"]].add(r["parent"])

train = parent_sets["train"]
val = parent_sets["val"]
test = parent_sets["test"]

overlap = (train & val) | (train & test) | (val & test)

record(
    "Parent scenes isolated across splits",
    not overlap,
    f"Cross-split parents: {len(overlap)}"
)

# 4. Transformation counts
print("\n===== TRANSFORMATION COUNTS =====")
for partition in ["train", "val", "test"]:
    rows = [r for r in split_rows if r["partition"] == partition]
    counts = Counter(r["transformation"] for r in rows)
    print(partition, len(rows), dict(counts))

# 5. Generation manifest correspondence
generation_by_image = {
    r["image"]: r for r in generation
}

mapping_errors = []
for r in split_rows:
    g = generation_by_image.get(r["image"])
    if not g:
        mapping_errors.append((r["id"], "MISSING_GENERATION"))
    elif (
        g["parent"] != r["parent"] or
        g["transformation"] != r["transformation"]
    ):
        mapping_errors.append((r["id"], "MAPPING_MISMATCH"))

record(
    "Generation manifest correspondence",
    not mapping_errors,
    f"Errors: {len(mapping_errors)}"
)

# 6. File existence
missing = []
for r in split_rows:
    partition = r["partition"]
    image = SPLIT / partition / "images" / r["image"]
    label = SPLIT / partition / "labels" / r["label"]

    if not image.is_file():
        missing.append((r["id"], "IMAGE"))
    if not label.is_file():
        missing.append((r["id"], "LABEL"))

record(
    "Split image and label existence",
    not missing,
    f"Missing files: {len(missing)}"
)

# 7. Exact duplicate image hashes across partitions
hash_partitions = defaultdict(set)
hash_files = defaultdict(list)

for r in split_rows:
    path = SPLIT / r["partition"] / "images" / r["image"]
    if path.is_file():
        h = digest(path)
        hash_partitions[h].add(r["partition"])
        hash_files[h].append(r["id"])

cross_duplicates = [
    (h, hash_files[h], sorted(hash_partitions[h]))
    for h in hash_partitions
    if len(hash_partitions[h]) > 1
]

record(
    "Exact pixel-file duplicates across splits",
    not cross_duplicates,
    f"Duplicate groups: {len(cross_duplicates)}"
)

# 8. Save detailed reports
with (OUT / "leakage_audit_checks.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=checks[0].keys())
    w.writeheader()
    w.writerows(checks)

with (OUT / "cross_split_duplicate_images.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    w = csv.writer(f)
    w.writerow(["sha256", "record_ids", "partitions"])
    w.writerows(cross_duplicates)

print("\n===== FINAL LEAKAGE AUDIT =====")
print("Checks passed:", sum(x["result"] == "PASS" for x in checks))
print("Checks failed:", sum(x["result"] == "FAIL" for x in checks))
print("Cross-split parent overlap:", len(overlap))
print("Cross-split duplicate groups:", len(cross_duplicates))
print("Output:", OUT)
print("Original dataset modified: NO")
