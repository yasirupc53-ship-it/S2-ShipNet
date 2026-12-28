from pathlib import Path
from PIL import Image, ImageDraw
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
SEARCH = ROOT / "results" / "background_training_review_v2"

csv_files = list(SEARCH.rglob("final_approved_backgrounds.csv"))

if len(csv_files) != 1:
    raise RuntimeError(
        f"Expected exactly one master CSV, found {len(csv_files)}: {csv_files}"
    )

CSV_FILE = csv_files[0]

suspects = [
    "background_00004_0_128.png",
    "background_00027_11_128.png",
    "background_00082_19_128.png",
    "background_00083_19_128.png",
    "background_00101_21_128.png",
    "background_00107_21_192.png",
    "background_00140_24_192.png",
    "background_00141_24_192.png",
    "background_00162_26_128.png",
    "background_00169_26_256.png",
    "background_00172_27_128.png",
    "background_00244_33_128.png",
    "background_00593_73_192.png",
]

OUT = ROOT / "results" / "template_quality_inspection_v3" / "background_detailed_review_13"
OUT.mkdir(parents=True, exist_ok=True)

with CSV_FILE.open(encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

lookup = {r["filename"]: r for r in records}

manifest = []

for name in suspects:
    record = lookup.get(name)

    if record is None:
        print("NOT FOUND IN MASTER:", name)
        continue

    source = Path(record["image_path"])

    if not source.is_file():
        print("MISSING IMAGE:", name)
        continue

    with Image.open(source) as im:
        original = im.convert("L")
        enlarged = original.resize(
            (original.width * 4, original.height * 4),
            Image.Resampling.NEAREST
        )

        output = OUT / name.replace(".png", "_detail.png")
        enlarged.save(output)

    manifest.append({
        "filename": name,
        "image_path": str(source),
        "enlarged_review": str(output),
        "decision": "PENDING_MANUAL_INSPECTION"
    })

    print("Prepared:", name)

with (OUT / "detailed_review_manifest.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=manifest[0].keys())
    writer.writeheader()
    writer.writerows(manifest)

print("\nDETAILED REVIEW COMPLETE")
print("Images:", len(manifest))
print("Output:", OUT)
print("Original backgrounds modified: NO")
