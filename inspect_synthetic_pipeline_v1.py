from pathlib import Path
import csv

P = Path(r"C:\PythonProjects\S2-ShipNet-Code")

print("\n========== SYNTHETIC GENERATION SCRIPTS ==========")

for f in sorted(P.rglob("*.py")):
    if any(x in f.parts for x in (
        ".venv", "venv", "__pycache__", ".git"
    )):
        continue

    name = f.name.lower()
    if any(k in name for k in (
        "synthetic", "background", "template",
        "composite", "generate", "placement", "label"
    )):
        print(f.relative_to(P))

print("\n========== STAGE 2 FILES ==========")

stage = P / "datasets" / "stage2_synthetic_sar"

for folder in ("templates", "background_candidates"):
    d = stage / folder
    if d.exists():
        files = [x for x in d.iterdir() if x.is_file()]
        print(folder, "files:", len(files))

print("\n========== REVIEW MANIFEST ==========")

manifest = (
    P / "results/template_quality_inspection_v3/"
    "background_detailed_review_13/"
    "background_detailed_review_decisions_v1.csv"
)

with manifest.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    print("Columns:", reader.fieldnames)
    for row in list(reader)[:3]:
        print(row)

print("\n========== EXISTING SYNTHETIC METADATA ==========")

for f in sorted(stage.rglob("*.csv")):
    print("\nCSV:", f.relative_to(P))
    try:
        with f.open("r", encoding="utf-8-sig", newline="") as h:
            r = csv.reader(h)
            print("Header:", next(r, []))
            print("Example:", next(r, []))
    except Exception as e:
        print("Could not inspect:", e)

print("\nINSPECTION COMPLETE")
print("No images, labels, models or datasets modified.")
