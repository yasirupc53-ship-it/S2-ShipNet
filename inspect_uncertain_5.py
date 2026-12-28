from pathlib import Path
import csv
from PIL import Image, ImageDraw

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

REVIEW = ROOT / "results/template_quality_inspection_v3/parent_verified_visual_audit_33/parent_scene_visual_review_33_batch1.csv"
HASH_REPORT = ROOT / "parent_sha256_verification_33.csv"
MANIFEST = ROOT / "datasets/manifests/ship_template_manifest.csv"

OUT = ROOT / "results/template_quality_inspection_v3/uncertain_5_inspection_v3"
OUT.mkdir(parents=True, exist_ok=False)

def load_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

review = load_csv(REVIEW)
hash_rows = load_csv(HASH_REPORT)
manifest_rows = load_csv(MANIFEST)

hash_by_id = {r["template_id"]: r for r in hash_rows}
manifest_by_id = {r["template_id"]: r for r in manifest_rows}

uncertain = [
    r for r in review
    if r["visual_decision"] == "UNCERTAIN"
]

if len(uncertain) != 5:
    raise RuntimeError(
        f"Expected 5 uncertain records; found {len(uncertain)}"
    )

for r in uncertain:
    tid = r["template_id"]

    if tid not in hash_by_id or tid not in manifest_by_id:
        raise RuntimeError(f"Missing source information: {tid}")

    parent_path = Path(
        hash_by_id[tid]["verified_source_paths"]
    )

    if not parent_path.is_file():
        raise FileNotFoundError(parent_path)

    m = manifest_by_id[tid]

    with Image.open(parent_path) as im:
        image = im.convert("L")

    W, H = image.size

    # Original crop coordinates from manifest
    cl = int(m["crop_left"])
    ct = int(m["crop_top"])
    cr = int(m["crop_right"])
    cb = int(m["crop_bottom"])

    if not (0 <= cl < cr <= W and 0 <= ct < cb <= H):
        raise RuntimeError(f"Invalid crop coordinates for {tid}")

    cw = cr - cl
    ch = cb - ct

    # Original ship box from normalized manifest coordinates
    cx = cl + float(m["ship_center_x_local"]) * cw
    cy = ct + float(m["ship_center_y_local"]) * ch
    bw = float(m["ship_width_local"]) * cw
    bh = float(m["ship_height_local"]) * ch

    sx1 = round(cx - bw / 2)
    sy1 = round(cy - bh / 2)
    sx2 = round(cx + bw / 2)
    sy2 = round(cy + bh / 2)

    # Show broad parent context
    mx = max(160, cw * 8)
    my = max(160, ch * 8)

    left = max(0, cl - mx)
    top = max(0, ct - my)
    right = min(W, cr + mx)
    bottom = min(H, cb + my)

    crop = image.crop((left, top, right, bottom))

    # Enlarged context, retaining original pixel values
    scale = min(3, max(1, 1200 // max(crop.size)))
    crop = crop.resize(
        (crop.width * scale, crop.height * scale),
        Image.Resampling.NEAREST
    ).convert("RGB")

    draw = ImageDraw.Draw(crop)

    def box(coords):
        return tuple(
            (v - offset) * scale
            for v, offset in zip(
                coords,
                [left, top, left, top]
            )
        )

    # Yellow = original template crop
    draw.rectangle(
        box((cl, ct, cr, cb)),
        outline="yellow",
        width=3
    )

    # Red = original ship annotation
    draw.rectangle(
        box((sx1, sy1, sx2, sy2)),
        outline="red",
        width=3
    )

    output = OUT / f"{tid}_full_context.png"
    crop.save(output)

    print("Created:", output.name)

print("\nFIVE-CASE INSPECTION PACKAGE COMPLETE")
print("Original images modified: NO")
print("Original manifest modified: NO")
print("Output:", OUT)
