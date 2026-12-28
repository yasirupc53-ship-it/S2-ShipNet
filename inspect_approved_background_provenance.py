from pathlib import Path
import csv
from collections import Counter

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MASTER = ROOT / "results/background_training_review_v2/pending_review_round2/FINAL_MASTER_RECONCILIATION_20261224_225024"

CSV_FILE = MASTER / "final_approved_backgrounds.csv"

if not CSV_FILE.exists():
    raise FileNotFoundError(CSV_FILE)

with CSV_FILE.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    print("COLUMNS:", reader.fieldnames)

print("\nTOTAL APPROVED BACKGROUNDS:", len(rows))

for i, row in enumerate(rows[:15], 1):
    print("\nBACKGROUND", i)
    for key, value in row.items():
        print(f"{key}: {value}")

path_columns = [
    c for c in rows[0]
    if "path" in c.lower() or "file" in c.lower()
]

for column in path_columns:
    existing = sum(
        Path(row[column]).is_file()
        for row in rows if row.get(column)
    )
    print(f"\n{column}: {existing}/{len(rows)} files exist")

print("\nBACKGROUND PROVENANCE INSPECTION COMPLETE")
