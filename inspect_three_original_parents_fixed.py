from pathlib import Path
from PIL import Image, ImageDraw
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
SOURCE = ROOT / "datasets/imported_sstd"
OUT = ROOT / "results/template_quality_inspection_v3/parent_independence_audit_v1"

OUT.mkdir(parents=True, exist_ok=True)

parents = ["74.png", "67.png", "59.png"]
records = []
loaded = []

for name in parents:
    matches = list(SOURCE.rglob(name))

    if len(matches) != 1:
        raise RuntimeError(
            f"{name}: expected exactly one original image, "
            f"found {len(matches)}: {matches}"
        )

    path = matches[0]

    with Image.open(path) as im:
        image = im.convert("L").copy()

    loaded.append((name, path, image))
    records.append({
        "parent": name,
        "path": str(path),
        "width": image.width,
        "height": image.height
    })

    print("Verified:", name, image.size, path)

W, H = 640, 640
sheet = Image.new("RGB", (W * 3, H + 65), "white")
draw = ImageDraw.Draw(sheet)

for i, (name, path, image) in enumerate(loaded):
    image.thumbnail((W - 20, H - 20))
    canvas = Image.new("L", (W, H), 0)
    canvas.paste(image, ((W-image.width)//2, (H-image.height)//2))

    sheet.paste(canvas.convert("RGB"), (i * W, 65))
    draw.text((i * W + 15, 20), f"ORIGINAL PARENT: {name}", fill="black")

output = OUT / "three_original_parent_scenes.jpg"
sheet.save(output, quality=95)

with (OUT / "original_parent_inventory.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\nSUCCESS")
print("Original parent scenes:", len(loaded))
print("Comparison image:", output)
print("Original images modified: NO")
