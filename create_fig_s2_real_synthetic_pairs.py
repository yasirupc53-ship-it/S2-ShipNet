"""Create Fig. S2 from four existing, traceable S2-ShipNet image pairs.

Run from the project root: python create_fig_s2_real_synthetic_pairs.py
Only reads existing datasets; saves a new 300-dpi PNG and provenance JSON.
Requires Pillow. No training or new synthetic data generation is performed.
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_SAMPLES = ["s2shipnet_aug_0005.png", "s2shipnet_aug_0011.png",
                   "s2shipnet_aug_0013.png", "s2shipnet_aug_0015.png"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def basename(value):
    return PureWindowsPath(value).name if "\\" in value else Path(value).name


def member(directory, value):
    path = directory / basename(value)
    if path.resolve().parent != directory.resolve() or not path.is_file():
        raise RuntimeError(f"Missing or out-of-directory file: {path}")
    return path


def labels(path):
    records = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        if c != 0 or not all(math.isfinite(v) for v in (x, y, w, h)):
            raise RuntimeError(f"Invalid annotation: {path}")
        if w <= 0 or h <= 0 or min(x-w/2, y-h/2) < -2e-6 or max(x+w/2, y+h/2) > 1+2e-6:
            raise RuntimeError(f"Out-of-bounds annotation: {path}")
        records.append((c, x, y, w, h))
    return records


def transform_boxes(boxes, transform):
    degrees = int(transform["rotation_ccw_degrees"])
    if degrees not in (0, 90, 180, 270):
        raise RuntimeError(f"Unexpected rotation: {degrees}")
    output = []
    for c, x, y, w, h in boxes:
        if transform["flip_horizontal"]:
            x = 1 - x
        if transform["flip_vertical"]:
            y = 1 - y
        for _ in range(degrees // 90):
            x, y, w, h = y, 1-x, h, w
        output.append((c, x, y, w, h))
    return output


def check_pair(row, train, batch):
    source = member(train / "images", row["source_image"])
    source_label = member(train / "labels", row["source_label"])
    output = member(batch / "images", row["image"])
    output_label = member(batch / "labels", row["label"])
    for path, expected in [(source, row["source_sha256"]), (output, row["output_sha256"])]:
        if sha256(path).lower() != expected.lower():
            raise RuntimeError(f"SHA-256 mismatch: {path}")
    with Image.open(source) as im:
        original = im.convert("L")
    with Image.open(output) as im:
        synthetic = im.convert("L")
    if original.size != (640, 640) or synthetic.size != original.size:
        raise RuntimeError(f"Unexpected image dimensions: {source}, {output}")
    original_boxes = labels(source_label)
    synthetic_boxes = labels(output_label)
    transform = json.loads(row["transform"])
    expected = transform_boxes(original_boxes, transform)
    if not original_boxes or len(original_boxes) != len(synthetic_boxes) or len(original_boxes) != int(row["number_of_boxes"]):
        raise RuntimeError(f"Ship counts disagree or are empty: {output}")
    # Compare independent of label row ordering; permit decimal YOLO rounding.
    unmatched = synthetic_boxes.copy()
    for a in expected:
        i = next((i for i, b in enumerate(unmatched) if max(abs(x-y) for x, y in zip(a, b)) <= 2e-6), None)
        if i is None:
            raise RuntimeError(f"Transformed annotation mismatch: {output_label}")
        unmatched.pop(i)
    metadata = {
        "source": str(source), "source_label": str(source_label),
        "synthetic": str(output), "synthetic_label": str(output_label),
        "source_sha256": row["source_sha256"], "output_sha256": row["output_sha256"],
        "source_label_sha256": sha256(source_label), "synthetic_label_sha256": sha256(output_label),
        "number_of_boxes": len(original_boxes), "transform": transform, "seed": row.get("seed")
    }
    return original, synthetic, original_boxes, synthetic_boxes, metadata


def font(size, bold=False):
    name = "Bold" if bold else "Regular"
    candidates = [
        f"/usr/share/fonts/truetype/liberation2/LiberationSerif-{name}.ttf",
        f"/usr/share/fonts/truetype/liberation/LiberationSerif-{name}.ttf",
        "/mnt/c/Windows/Fonts/timesbd.ttf" if bold else "/mnt/c/Windows/Fonts/times.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def compose(pairs, draw_boxes):
    tile = 640
    gap = 30
    margin = 24
    header = 76
    row_gap = 34
    footer = 68
    width = 2*margin + 4*tile + 3*gap
    height = 2*margin + 2*(header+tile) + row_gap + footer
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    heading_font = font(48, True)
    panel_font = font(38)
    top = margin+header
    bottom = top+tile+row_gap+header
    d.text((width/2, margin+5), "Original real SAR training images", font=heading_font, fill="#171717", anchor="mt")
    d.text((width/2, bottom-header+5), "Generated synthetic SAR images", font=heading_font, fill="#171717", anchor="mt")
    for i, pair in enumerate(pairs):
        x = margin+i*(tile+gap)
        for im, y, bs in [(pair[0], top, pair[2]), (pair[1], bottom, pair[3])]:
            canvas.paste(im.convert("RGB"), (x, y))
            d.rectangle((x-1, y-1, x+tile, y+tile), outline="#161616", width=2)
            if draw_boxes:
                for _, cx, cy, bw, bh in bs:
                    bb = (round(x+(cx-bw/2)*tile), round(y+(cy-bh/2)*tile),
                          round(x+(cx+bw/2)*tile), round(y+(cy+bh/2)*tile))
                    bb = (max(x,bb[0]), max(y,bb[1]), min(x+tile-1,bb[2]), min(y+tile-1,bb[3]))
                    d.rectangle(bb, outline="#ff4646", width=2)
        d.text((x+tile/2, bottom+tile+18), f"({chr(97+i)})", font=panel_font, fill="#171717", anchor="mt")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--batch", choices=["pilot", "batch_908"], default="pilot")
    parser.add_argument("--samples", nargs=4, default=DEFAULT_SAMPLES)
    parser.add_argument("--no-boxes", action="store_true", help="Show raw grayscale samples without annotation overlays.")
    args = parser.parse_args()
    root = args.root.resolve()
    train = root / "datasets/final_dataset_972_split/train"
    batch = root / "datasets/synthetic_928_v1" / args.batch
    manifest = batch / "manifests/augmentation_manifest.csv"
    if len(set(args.samples)) != 4:
        raise RuntimeError("Specify four distinct generated images.")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    pairs = []
    for sample in args.samples:
        matches = [r for r in rows if basename(r["image"]) == sample]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one manifest entry for {sample}; found {len(matches)}")
        pairs.append(check_pair(matches[0], train, batch))
    if len({p[4]["source_sha256"] for p in pairs}) != 4:
        raise RuntimeError("Selected examples share an original image. Use --samples to select distinct sources.")
    if len({p[4]["output_sha256"] for p in pairs}) != 4:
        raise RuntimeError("Duplicate synthetic output detected.")
    figure = compose(pairs, not args.no_boxes)
    out = root / "results/synthetic_928_v1/paper_figures" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "Fig_S2_Real_and_Synthetic_SAR_Images.png"
    figure.save(path, dpi=(300, 300))
    (out / "Fig_S2_provenance.json").write_text(json.dumps({
        "manifest": str(manifest), "annotation_overlays": not args.no_boxes,
        "pairs": [p[4] for p in pairs]
    }, indent=2), encoding="utf-8")
    print("PASS: Four distinct, hash-verified training-source image pairs; annotations verified.")
    for p in pairs:
        print(f"  {Path(p[4]['source']).name} -> {Path(p[4]['synthetic']).name}")
    print(f"Figure: {path}")
    print("No dataset files modified. No new training performed.")


if __name__ == "__main__":
    main()
