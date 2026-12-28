import csv
from pathlib import Path
from collections import Counter

new_file = Path(
r"C:\PythonProjects\S2-ShipNet-Code\results\template_quality_inspection_v3\parent_verified_visual_audit_33\parent_scene_visual_review_33_batch1.csv"
)

master_file = Path(
r"C:\PythonProjects\S2-ShipNet-Code\results\template_quality_inspection_v3\visual_review_pending_next_20261225_090543\v12_visual_decisions_pending_review_all_86_crop_reviewed.csv"
)

def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

print("===== NEW VISUAL REVIEW =====")

if not new_file.exists():
    raise FileNotFoundError(new_file)

new = read_csv(new_file)

ids = [r["template_id"] for r in new]
counts = Counter(r["visual_decision"] for r in new)

print("Total records:", len(new))
print("Unique IDs:", len(set(ids)))
print("Duplicate IDs:", [x for x, n in Counter(ids).items() if n > 1])

print("\nDecision counts:")
for decision, count in counts.items():
    print(decision, ":", count)

print("\n===== ORIGINAL REVIEW FILE =====")

if master_file.exists():
    master = read_csv(master_file)
    master_ids = {r["template_id"] for r in master}
    new_ids = set(ids)

    print("Master records:", len(master))
    print("Matching IDs:", len(new_ids & master_ids))
    print("Missing from master:", sorted(new_ids - master_ids))
    print("Other master IDs:", len(master_ids - new_ids))
else:
    print("MASTER CSV NOT FOUND")

print("\nVALIDATION COMPLETE")
print("No original files modified.")
