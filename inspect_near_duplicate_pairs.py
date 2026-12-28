from pathlib import Path
from PIL import Image, ImageDraw
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
SPLIT = ROOT / "datasets/final_dataset_972_split"

CANDIDATES = (
    ROOT / "results/template_quality_inspection_v3/near_duplicate_audit_v1/near_duplicate_candidates.csv"
)

OUT = ROOT / "results/template_quality_inspection_v3/near_duplicate_visual_review_v1"
OUT.mkdir(parents=True, exist_ok=False)

with CANDIDATES.open("r", encoding="utf-8-sig", newline="") as f:
    pairs = list(csv.DictReader(f))

if not pairs:
    raise RuntimeError("No candidate pairs found.")

manifest_path = SPLIT / "split_manifest.csv"

with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
    manifest = list(csv.DictReader(f))

metadata = {
    (r["partition"], r["image"]): r
    for r in manifest
}

thumb_w, thumb_h = 480, 480
row_h = 560

sheet = Image.new(
    "RGB",
    (thumb_w * 2 + 40, row_h * len(pairs) + 30),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, pair in enumerate(pairs):

    y = 20 + i * row_h

    a = SPLIT / pair["split_a"] / "images" / pair["image_a"]
    b = SPLIT / pair["split_b"] / "images" / pair["image_b"]

    for j, path in enumerate([a, b]):

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as im:
            im = im.convert("L")
            im.thumbnail((thumb_w, thumb_h))
            canvas = Image.new("L", (thumb_w, thumb_h), 0)
            canvas.paste(
                im,
                ((thumb_w-im.width)//2, (thumb_h-im.height)//2)
            )
            canvas = canvas.convert("RGB")

        x = 10 + j * (thumb_w + 20)
        sheet.paste(canvas, (x, y + 55))

        split = pair["split_a"] if j == 0 else pair["split_b"]
        filename = pair["image_a"] if j == 0 else pair["image_b"]

        meta = metadata.get((split, filename), {})

        draw.text(
            (x, y + 10),
            f"{split.upper()}: {filename}",
            fill="black"
        )

        draw.text(
            (x, y + 525),
            f"Parent: {meta.get('parent', 'unknown')} | "
            f"Transformation: {meta.get('transformation', 'unknown')}",
            fill="black"
        )

    draw.text(
        (10, y + 545),
        f"PAIR {i+1} | dHash distance: {pair['dhash_distance']}",
        fill="red"
    )

    print(f"Prepared pair {i+1}/{len(pairs)}")

sheet_path = OUT / "five_near_duplicate_pairs.jpg"
sheet.save(sheet_path, quality=95)

print("\nVISUAL REVIEW CREATED")
print("Candidate pairs:", len(pairs))
print("Contact sheet:", sheet_path)
print("Original images modified: NO")
print("Original manifests modified: NO")
