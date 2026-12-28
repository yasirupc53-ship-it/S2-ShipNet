from pathlib import Path
import csv
import math
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MANIFEST = ROOT / "datasets/manifests/ship_template_manifest.csv"
HASH_REPORT = ROOT / "parent_sha256_verification_33.csv"

OUT = ROOT / "results/template_quality_inspection_v3/parent_verified_visual_audit_33"

OUT.mkdir(parents=True, exist_ok=False)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

manifest = read_csv(MANIFEST)
hash_rows = read_csv(HASH_REPORT)

manifest_by_id = {r["template_id"]: r for r in manifest}

if len(hash_rows) != 33:
    raise RuntimeError("Expected exactly 33 pending templates.")

if any(r["status"] != "EXACT_HASH_UNIQUE" for r in hash_rows):
    raise RuntimeError("Not all parent images passed SHA-256 verification.")

individual = OUT / "individual_panels"
individual.mkdir()

records = []

try:
    font = ImageFont.truetype("arial.ttf", 18)
except OSError:
    font = ImageFont.load_default()

for i, h in enumerate(hash_rows, 1):

    tid = h["template_id"]
    m = manifest_by_id[tid]

    parent_path = Path(h["verified_source_paths"])

    with Image.open(parent_path) as im:
        parent = im.convert("L")

    W, H = parent.size

    cl = int(m["crop_left"])
    ct = int(m["crop_top"])
    cr = int(m["crop_right"])
    cb = int(m["crop_bottom"])

    if not (0 <= cl < cr <= W and 0 <= ct < cb <= H):
        raise RuntimeError(f"Invalid crop coordinates: {tid}")

    cw = cr - cl
    ch = cb - ct

    cx = cl + float(m["ship_center_x_local"]) * cw
    cy = ct + float(m["ship_center_y_local"]) * ch
    bw = float(m["ship_width_local"]) * cw
    bh = float(m["ship_height_local"]) * ch

    x1 = max(0, round(cx - bw / 2))
    y1 = max(0, round(cy - bh / 2))
    x2 = min(W, round(cx + bw / 2))
    y2 = min(H, round(cy + bh / 2))

    # Create a contextual panel around the original crop.
    margin_x = max(20, cw)
    margin_y = max(20, ch)

    px1 = max(0, cl - margin_x)
    py1 = max(0, ct - margin_y)
    px2 = min(W, cr + margin_x)
    py2 = min(H, cb + margin_y)

    context = parent.crop((px1, py1, px2, py2))

    scale = max(1, min(4, 900 // max(context.size)))
    context = context.resize(
        (context.width * scale, context.height * scale),
        Image.Resampling.NEAREST
    ).convert("RGB")

    draw = ImageDraw.Draw(context)

    def scaled_box(box):
        return tuple(
            round((v - offset) * scale)
            for v, offset in zip(
                box,
                [px1, py1, px1, py1]
            )
        )

    crop_box = scaled_box((cl, ct, cr, cb))
    ship_box = scaled_box((x1, y1, x2, y2))

    draw.rectangle(crop_box, outline="yellow", width=2)
    draw.rectangle(ship_box, outline="red", width=3)

    header = Image.new("RGB", (context.width, 48), "black")
    ImageDraw.Draw(header).text(
        (10, 10),
        f"{tid} | Parent: {m['parent_image']} | ORIGINAL CONTEXT",
        fill="white",
        font=font
    )

    panel = Image.new(
        "RGB",
        (context.width, context.height + 48),
        "black"
    )
    panel.paste(header, (0, 0))
    panel.paste(context, (0, 48))

    panel_path = individual / f"{tid}_inspection.png"
    panel.save(panel_path)

    records.append({
        "template_id": tid,
        "parent_image": m["parent_image"],
        "verified_parent_path": str(parent_path),
        "parent_sha256": m["parent_sha256"],
        "template_file": m["template_file"],
        "original_crop_x1": cl,
        "original_crop_y1": ct,
        "original_crop_x2": cr,
        "original_crop_y2": cb,
        "ship_box_x1": x1,
        "ship_box_y1": y1,
        "ship_box_x2": x2,
        "ship_box_y2": y2,
        "inspection_image": str(panel_path),
        "visual_decision": "PENDING",
        "review_notes": ""
    })

    print(f"Prepared {i}/33: {tid}")

# Create separate contact sheets, four cases per sheet.
sheet_dir = OUT / "contact_sheets"
sheet_dir.mkdir()

for start in range(0, len(records), 4):

    batch = records[start:start + 4]
    panels = [
        Image.open(r["inspection_image"]).convert("RGB")
        for r in batch
    ]

    cell_w = max(p.width for p in panels)
    cell_h = max(p.height for p in panels)

    sheet = Image.new(
        "RGB",
        (cell_w * 2, cell_h * 2),
        "black"
    )

    for j, panel in enumerate(panels):
        x = (j % 2) * cell_w
        y = (j // 2) * cell_h
        sheet.paste(panel, (x, y))

    number = start // 4 + 1
    sheet.save(sheet_dir / f"inspection_{number:02d}.jpg", quality=95)

# Separate review decision CSV.
decision_file = OUT / "parent_verified_33_visual_decisions.csv"

with decision_file.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\n========== VISUAL AUDIT PACKAGE ==========")
print("Verified parent images:", len(records))
print("Individual inspection panels:", len(records))
print("Contact sheets:", math.ceil(len(records) / 4))
print("Decisions automatically changed: 0")
print("Original images modified: NO")
print("Original manifest modified: NO")
print("Output:", OUT)
