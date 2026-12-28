from pathlib import Path
from PIL import Image, ImageDraw
import math

folder = Path(
    r"C:\PythonProjects\S2-ShipNet-Code\results\template_quality_inspection_v3\background_detailed_review_13"
)

files = sorted(folder.glob("*_detail.png"))
W, H = 320, 360
cols = 3
rows = math.ceil(len(files) / cols)

sheet = Image.new("RGB", (cols * W, rows * H), "white")
draw = ImageDraw.Draw(sheet)

for i, path in enumerate(files):
    im = Image.open(path).convert("RGB")
    im.thumbnail((300, 300))

    x = (i % cols) * W + 10
    y = (i // cols) * H + 35

    sheet.paste(im, (x, y))
    draw.text((x, y - 23), path.name, fill="black")

out = folder / "background_detail_contact_sheet.jpg"
sheet.save(out, quality=95)

print("Created:", out)
print("Images:", len(files))
