from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
BASE = ROOT / "datasets/synthetic_928_v1/pilot"

images = sorted((BASE / "images").glob("*.png"))
labels = BASE / "labels"

thumb_w, thumb_h = 320, 320
cols = 4
rows = math.ceil(len(images) / cols)

sheet = Image.new("RGB", (cols * thumb_w, rows * 350), "white")
draw = ImageDraw.Draw(sheet)

for i, path in enumerate(images):
    im = Image.open(path).convert("L")
    w, h = im.size
    im.thumbnail((300, 300))
    x = (i % cols) * thumb_w + 10
    y = (i // cols) * 350 + 25

    sheet.paste(im.convert("RGB"), (x, y))

    label = labels / f"{path.stem}.txt"
    for line in label.read_text().splitlines():
        c, cx, cy, bw, bh = map(float, line.split())
        x1 = x + (cx - bw/2) * im.width
        y1 = y + (cy - bh/2) * im.height
        x2 = x + (cx + bw/2) * im.width
        y2 = y + (cy + bh/2) * im.height
        draw.rectangle((x1, y1, x2, y2), outline="red", width=2)

    draw.text((x, y-18), path.name, fill="black")

out = ROOT / "results/synthetic_928_v1/contact_sheets/pilot_20_review.jpg"
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out, quality=95)

print("Contact sheet:", out)
print("Images:", len(images))
