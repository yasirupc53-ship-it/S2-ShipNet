from pathlib import Path
from PIL import Image, ImageDraw
import csv
import math

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MASTER = ROOT / "results/background_training_review_v2/pending_review_round2/FINAL_MASTER_RECONCILIATION_20261224_225024"

CSV_FILE = MASTER / "final_approved_backgrounds.csv"
OUT = ROOT / "results/template_quality_inspection_v3/background_visual_audit_175"

OUT.mkdir(parents=True, exist_ok=True)

with CSV_FILE.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

CELL_W, CELL_H = 220, 220
COLS, ROWS = 5, 5
PER_SHEET = COLS * ROWS

for start in range(0, len(rows), PER_SHEET):
    batch = rows[start:start + PER_SHEET]
    sheet = Image.new(
        "RGB",
        (COLS * CELL_W, ROWS * CELL_H + 45),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    draw.text(
        (12, 12),
        f"BACKGROUND VISUAL AUDIT: {start+1}-{start+len(batch)}",
        fill="black"
    )

    for j, record in enumerate(batch):
        path = Path(record["image_path"])

        if not path.is_file():
            continue

        with Image.open(path) as im:
            im = im.convert("L")
            im.thumbnail((CELL_W-12, CELL_H-55))
            thumb = im.copy()

        x = (j % COLS) * CELL_W
        y = 45 + (j // COLS) * CELL_H

        sheet.paste(thumb.convert("RGB"), (x+6, y+5))

        name = record["filename"]
        source = record["decision_source"]

        draw.text(
            (x+6, y+CELL_H-45),
            name[:31],
            fill="black"
        )
        draw.text(
            (x+6, y+CELL_H-25),
            source,
            fill="blue"
        )

    number = start // PER_SHEET + 1
    output = OUT / f"background_review_batch_{number:02d}.jpg"
    sheet.save(output, quality=94)

    print("Created:", output.name)

print("\nVISUAL AUDIT PACKAGE COMPLETE")
print("Background records:", len(rows))
print("Batches:", math.ceil(len(rows)/PER_SHEET))
print("Output:", OUT)
print("Original backgrounds modified: NO")
