from pathlib import Path
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code\datasets\stage2_synthetic_sar")

print("=" * 85)
print("STAGE 2 SYNTHETIC DATASET AUDIT")
print("=" * 85)

for folder in sorted(ROOT.rglob("*")):
    if not folder.is_dir():
        continue

    files = [f for f in folder.iterdir() if f.is_file()]
    if files:
        print(f"\nFOLDER: {folder.relative_to(ROOT)}")
        print("Files:", len(files))

        extensions = {}
        for f in files:
            extensions[f.suffix.lower()] = extensions.get(f.suffix.lower(), 0) + 1

        print("Extensions:", extensions)
        print("Examples:", [f.name for f in files[:5]])

for manifest in ROOT.rglob("*.csv"):
    print("\n" + "=" * 70)
    print("MANIFEST:", manifest.relative_to(ROOT))

    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        print("Records:", len(rows))
        print("Columns:", reader.fieldnames)

        for row in rows[:3]:
            print(row)

    except Exception as e:
        print("READ ERROR:", e)

print("\nSTAGE 2 AUDIT COMPLETE")
