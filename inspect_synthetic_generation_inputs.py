from pathlib import Path
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
DATA = ROOT / "datasets"
STAGE = DATA / "stage2_synthetic_sar"

print("\n1. SYNTHETIC GENERATION SCRIPTS")
print("=" * 70)

for folder in [ROOT / "source", ROOT / "scripts", ROOT / "tools"]:
    if folder.exists():
        for p in folder.rglob("*.py"):
            if any(k in p.name.lower() for k in
                   ["synthetic", "composite", "background", "template",
                    "generate", "stage2", "sar"]):
                print(p)

print("\n2. IMPORTANT MANIFESTS")
print("=" * 70)

manifests = [
    DATA / "manifests" / "ship_template_manifest.csv",
    DATA / "manifests" / "background_candidate_manifest.csv",
    DATA / "stage2_synthetic_sar" / "pilot_shortlist_v2" /
        "pilot_12_selection_v2.csv",
]

for path in manifests:
    print("\nFILE:", path)
    if not path.exists():
        print("NOT FOUND")
        continue

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        print("Records:", len(rows))
        print("Columns:", reader.fieldnames)

        for row in rows[:2]:
            print(row)

print("\n3. EXISTING STAGE 2 OUTPUT DIRECTORIES")
print("=" * 70)

for p in STAGE.iterdir():
    if p.is_dir():
        print(p.name)

print("\nINSPECTION COMPLETE. NO FILES MODIFIED.")
