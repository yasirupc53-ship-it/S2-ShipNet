from pathlib import Path
from PIL import Image, ImageDraw
import hashlib
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
DATA = ROOT / "datasets"

PARENTS = ["74.png", "67.png", "59.png"]

SEARCH_DIRS = [
    DATA / "imported_sstd",
    DATA / "final_dataset_972",
    DATA / "stage1_multiresolution",
    DATA / "stage2_synthetic_sar",
]

OUT = ROOT / "results/template_quality_inspection_v3/parent_independence_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)

records = []
images = []

for name in PARENTS:
    matches = []

    for folder in SEARCH_DIRS:
        if folder.exists():
            matches.extend(
                p for p in folder.rglob(name)
                if p.is_file() and p.suffix.lower() in
                [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
            )

    unique = sorted(set(matches))

    print("\nPARENT:", name)
    print("Matches:", len(unique))

    for path in unique:
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        with Image.open(path) as im:
            image = im.convert("L")
            dimensions = image.size
            pixel_hash = hashlib.sha256(
                image.tobytes()
            ).hexdigest()

            records.append({
                "parent": name,
                "path": str(path),
                "dimensions": str(dimensions),
                "file_sha256": file_hash,
                "pixel_sha256": pixel_hash
            })

            print(" ", path)
            print("   Dimensions:", dimensions)
            print("   SHA256:", file_hash[:20])
            print("   Pixel hash:", pixel_hash[:20])

            if path.name == name:
                images.append((name, path, image.copy()))

with (OUT / "parent_source_inventory.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    if records:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

if len(images) == 3:
    W, H = 600, 600
    sheet = Image.new("RGB", (W * 3, H + 70), "white")
    draw = ImageDraw.Draw(sheet)

    for i, (name, path, im) in enumerate(images):
        im.thumbnail((W - 20, H - 20))
        canvas = Image.new("L", (W, H), 0)
        canvas.paste(im, ((W-im.width)//2, (H-im.height)//2))
        sheet.paste(canvas.convert("RGB"), (i * W, 60))
        draw.text((i * W + 15, 20), name + " | " + str(path.parent), fill="black")

    sheet.save(OUT / "three_original_parent_scenes.jpg", quality=95)

else:
    print("\nWARNING: Not all three parent images were resolved.")
    print("Found:", len(images), "of 3")

print("\nPARENT SOURCE AUDIT COMPLETE")
print("Inventory:", OUT / "parent_source_inventory.csv")
print("Output folder:", OUT)
print("Original files modified: NO")
