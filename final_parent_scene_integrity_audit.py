import csv
from pathlib import Path
from collections import Counter

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

BASE = ROOT / "results/template_quality_inspection_v3"

ORIGINAL = BASE / "visual_review_pending_next_20261225_090543/v12_visual_decisions_pending_review_all_86_crop_reviewed.csv"

APPROVED = BASE / "parent_verified_visual_audit_33/parent_scene_visual_review_33_APPROVED.csv"

MERGED = BASE / "parent_verified_visual_audit_33/master_86_parent_verified_consolidated_v1.csv"

MANIFEST = ROOT / "datasets/manifests/ship_template_manifest.csv"

REPORT = BASE / "parent_scene_final_integrity_audit_v1.csv"

def load(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

original = load(ORIGINAL)
approved = load(APPROVED)
merged = load(MERGED)
manifest = load(MANIFEST)

checks = []

def check(name, passed, details):
    checks.append({
        "check": name,
        "result": "PASS" if passed else "FAIL",
        "details": details
    })
    print(
        ("PASS" if passed else "FAIL"),
        "|", name, "|", details
    )

# 1. Record counts
check("Original master count", len(original) == 86, str(len(original)))
check("Approved review count", len(approved) == 33, str(len(approved)))
check("Consolidated master count", len(merged) == 86, str(len(merged)))

# 2. Unique IDs
def ids(rows):
    return [r["template_id"] for r in rows]

original_ids = set(ids(original))
approved_ids = set(ids(approved))
merged_ids = set(ids(merged))
manifest_ids = set(ids(manifest))

check(
    "Unique original IDs",
    len(original_ids) == len(original),
    str(len(original_ids))
)

check(
    "Unique approved IDs",
    len(approved_ids) == len(approved),
    str(len(approved_ids))
)

check(
    "Unique consolidated IDs",
    len(merged_ids) == len(merged),
    str(len(merged_ids))
)

# 3. Approved records belong to original master
check(
    "All approved IDs in original master",
    approved_ids.issubset(original_ids),
    str(len(approved_ids & original_ids)) + "/33"
)

# 4. Manifest correspondence
check(
    "All consolidated IDs in manifest",
    merged_ids.issubset(manifest_ids),
    str(len(merged_ids & manifest_ids)) + "/86"
)

# 5. Decision counts
counts = Counter(r["visual_decision"] for r in approved)

check(
    "Approved decision counts",
    counts == Counter({"ACCEPT": 29, "UNCERTAIN": 4}),
    str(dict(counts))
)

# 6. Verify every reviewed decision in merged file
approved_by_id = {r["template_id"]: r for r in approved}
merged_by_id = {r["template_id"]: r for r in merged}

decision_matches = True

for tid, r in approved_by_id.items():
    m = merged_by_id.get(tid)
    if not m:
        decision_matches = False
        break
    if m["parent_scene_visual_decision"] != r["visual_decision"]:
        decision_matches = False
        break
    if m["parent_scene_visual_note"] != r["review_note"]:
        decision_matches = False
        break

check(
    "Reviewed decisions match approved CSV",
    decision_matches,
    str(len(approved_by_id)) + " records checked"
)

# 7. Verify all original columns remain unchanged
original_columns = list(original[0].keys())
merged_columns = list(merged[0].keys())

columns_ok = all(c in merged_columns for c in original_columns)

values_ok = columns_ok

for r in original:
    tid = r["template_id"]
    m = merged_by_id.get(tid)

    if m is None:
        values_ok = False
        break

    for col in original_columns:
        if r[col] != m[col]:
            values_ok = False
            break

check(
    "Original columns and values preserved",
    values_ok,
    str(len(original_columns)) + " original columns checked"
)

# 8. Verify the other 53 records remain unchanged
other_ids = original_ids - approved_ids

other_ok = len(other_ids) == 53

for tid in other_ids:
    old = next(r for r in original if r["template_id"] == tid)
    new = merged_by_id.get(tid)

    if new is None:
        other_ok = False
        break

    if any(old[c] != new[c] for c in original_columns):
        other_ok = False
        break

    if new["parent_scene_visual_decision"] != "":
        other_ok = False
        break

check(
    "Other 53 records preserved",
    other_ok,
    str(len(other_ids)) + " records checked"
)

# 9. Final audit report
passed = sum(c["result"] == "PASS" for c in checks)
failed = sum(c["result"] == "FAIL" for c in checks)

if REPORT.exists():
    raise FileExistsError(
        "Audit report already exists; refusing to overwrite: " + str(REPORT)
    )

with REPORT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["check", "result", "details"]
    )
    writer.writeheader()
    writer.writerows(checks)

print("\n========== FINAL AUDIT SUMMARY ==========")
print("Checks passed:", passed)
print("Checks failed:", failed)
print("Final status:", "PASS" if failed == 0 else "REQUIRES ATTENTION")
print("Report:", REPORT)

