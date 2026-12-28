import csv
from pathlib import Path

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

REVIEW_DIR = ROOT / "results/template_quality_inspection_v3/parent_verified_visual_audit_33"

BATCH = REVIEW_DIR / "parent_scene_visual_review_33_batch1.csv"

MASTER = ROOT / "results/template_quality_inspection_v3/visual_review_pending_next_20261225_090543/v12_visual_decisions_pending_review_all_86_crop_reviewed.csv"

APPROVED = REVIEW_DIR / "parent_scene_visual_review_33_APPROVED.csv"

MERGED = REVIEW_DIR / "master_86_parent_verified_consolidated_v1.csv"

def load(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

if not BATCH.exists() or not MASTER.exists():
    raise FileNotFoundError("Required input CSV is missing.")

batch = load(BATCH)
master = load(MASTER)

# Validate IDs before any output is created.
batch_ids = [r["template_id"] for r in batch]
master_ids = [r["template_id"] for r in master]

if len(batch) != 33 or len(set(batch_ids)) != 33:
    raise RuntimeError("Batch must contain 33 unique records.")

if len(master) != 86 or len(set(master_ids)) != 86:
    raise RuntimeError("Master must contain 86 unique records.")

if not set(batch_ids).issubset(set(master_ids)):
    raise RuntimeError("Some batch IDs are missing from master.")

# Create approved review copy.
approved = []

for original in batch:
    r = dict(original)

    if r["template_id"] == "T00330":
        r["visual_decision"] = "ACCEPT"
        r["review_note"] = (
            "Accepted after full-context and original-label inspection."
        )

    approved.append(r)

counts = {}
for r in approved:
    d = r["visual_decision"]
    counts[d] = counts.get(d, 0) + 1

if counts != {"ACCEPT": 29, "UNCERTAIN": 4}:
    raise RuntimeError(f"Unexpected decision counts: {counts}")

# Preserve every original master column.
new_columns = [
    "parent_scene_visual_decision",
    "parent_scene_visual_note",
    "parent_scene_visual_review_source"
]

fields = list(master[0].keys())

for col in new_columns:
    if col in fields:
        raise RuntimeError(f"Column already exists: {col}")
    fields.append(col)

by_id = {r["template_id"]: r for r in approved}

merged = []

for original in master:
    r = dict(original)
    reviewed = by_id.get(r["template_id"])

    r["parent_scene_visual_decision"] = (
        reviewed["visual_decision"] if reviewed else ""
    )
    r["parent_scene_visual_note"] = (
        reviewed["review_note"] if reviewed else ""
    )
    r["parent_scene_visual_review_source"] = (
        "33_PARENT_SCENE_VISUAL_REVIEW" if reviewed else ""
    )

    merged.append(r)

# Save new files only; never overwrite existing files.
save(APPROVED, approved, list(approved[0].keys()))
save(MERGED, merged, fields)

# Verify the newly created files.
check_approved = load(APPROVED)
check_merged = load(MERGED)

matched = [
    r for r in check_merged
    if r["parent_scene_visual_decision"]
]

print("\n===== CONSOLIDATION REPORT =====")
print("Approved review records:", len(check_approved))
print("Consolidated master records:", len(check_merged))
print("Parent-scene matched records:", len(matched))
print("Unchanged master records:", len(check_merged) - len(matched))
print("Decision counts:", counts)
print("Original master columns preserved:", True)
print("Original input files overwritten: NO")
print("\nAPPROVED CSV:", APPROVED)
print("CONSOLIDATED CSV:", MERGED)
print("\nCONSOLIDATION COMPLETE")
