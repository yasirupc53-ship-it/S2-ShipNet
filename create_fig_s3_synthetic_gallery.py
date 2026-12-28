"""Create a 3 x 4 gallery of existing synthetic SAR images for Fig. S3.

Run in S2-ShipNet-Code: python create_fig_s3_synthetic_gallery.py
Requires Pillow. Reads stored images, verifies SHA-256 and training-source
provenance, and writes a new PNG and JSON. No training, no image generation,
no changes to data. All displayed tiles are original 640 x 640 output pixels.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path, PureWindowsPath
from PIL import Image

# Chosen from the previously reviewed contact sheet to cover varied scenes.
PREFERRED = [11, 13, 15, 4, 8, 5, 7, 16, 9, 6, 19, 10]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def basename(value):
    return PureWindowsPath(value).name if "\\" in value else Path(value).name


def safe_file(directory, value):
    p = directory / basename(value)
    if not p.is_file() or p.resolve().parent != directory.resolve():
        raise RuntimeError(f"Missing or out-of-directory file: {p}")
    return p


def read_manifest(batch):
    manifest = batch / "manifests/augmentation_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(root):
    train = root / "datasets/final_dataset_972_split/train/images"
    synthetic = root / "datasets/synthetic_928_v1"
    pilot = synthetic / "pilot"
    pilot_rows = read_manifest(pilot)
    by_name = {}
    for r in pilot_rows:
        name = basename(r["image"])
        if name in by_name:
            raise RuntimeError(f"Duplicate manifest entry: {name}")
        by_name[name] = r
    names = [f"s2shipnet_aug_{n:04d}.png" for n in PREFERRED]
    missing = [n for n in names if n not in by_name]
    if missing:
        raise RuntimeError(f"Preferred sample(s) missing from manifest: {missing}")
    candidates = [(pilot, by_name[n]) for n in names]
    candidates += [(pilot, r) for n, r in sorted(by_name.items()) if n not in names]
    selected = []
    sources, outputs = set(), set()

    def consider(candidates):
        for batch, r in candidates:
            if len(selected) == 12:
                return
            sh, oh = r["source_sha256"].lower(), r["output_sha256"].lower()
            if sh in sources or oh in outputs:
                continue
            if int(r["number_of_boxes"]) < 1:
                continue
            source = safe_file(train, r["source_image"])
            output = safe_file(batch / "images", r["image"])
            if sha256(source) != sh or sha256(output) != oh:
                raise RuntimeError(f"SHA-256 mismatch: {source} or {output}")
            with Image.open(output) as im:
                if im.size != (640, 640) or im.mode != "L":
                    raise RuntimeError(f"Unexpected image dimensions/mode: {output}, {im.size}, {im.mode}")
                tile = im.copy()
            with Image.open(source) as im:
                if im.size != (640, 640) or im.mode != "L":
                    raise RuntimeError(f"Unexpected training-source image: {source}")
                im.load()
            sources.add(sh)
            outputs.add(oh)
            selected.append((tile, {
                "source": str(source), "generated": str(output),
                "source_sha256": sh, "output_sha256": oh,
                "number_of_boxes": int(r["number_of_boxes"]),
                "transform": json.loads(r["transform"]),
                "manifest": str(batch / "manifests/augmentation_manifest.csv"),
            }))
    consider(candidates)
    if len(selected) < 12:
        batch = synthetic / "batch_908"
        consider([(batch, r) for r in read_manifest(batch)])
    if len(selected) != 12:
        raise RuntimeError("Could not select 12 distinct training-source images.")
    return selected


def compose(selected):
    tile, gap = 640, 8
    canvas = Image.new("L", (4*tile + 3*gap, 3*tile + 2*gap), 255)
    for i, (im, _) in enumerate(selected):
        x, y = (i % 4)*(tile+gap), (i // 4)*(tile+gap)
        canvas.paste(im, (x, y))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    selected = select(root)
    figure = compose(selected)
    out = root / "results/synthetic_928_v1/paper_figures" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "Fig_S3_Synthetic_SAR_Images.png"
    figure.save(path, dpi=(300, 300))
    (out / "Fig_S3_provenance.json").write_text(json.dumps({
        "layout": "3 rows x 4 columns, row-major",
        "annotation_overlays": False,
        "pixel_values": "unaltered stored grayscale images",
        "panels": [{"panel": i+1, **record} for i, (_, record) in enumerate(selected)]
    }, indent=2), encoding="utf-8")
    print("PASS: 12 distinct, hash-verified training-source and generated image pairs.")
    for i, (_, r) in enumerate(selected, 1):
        print(f"{i:02d}: {Path(r['source']).name} -> {Path(r['generated']).name}")
    print(f"Figure: {path}")
    print("No dataset files changed. No new samples generated. No training performed.")


if __name__ == "__main__":
    main()
