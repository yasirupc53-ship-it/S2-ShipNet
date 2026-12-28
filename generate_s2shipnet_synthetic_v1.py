"""
S2-ShipNet: training-only SAR scene augmentation pilot.

This is NOT ship cut-and-paste compositing. It creates label-preserving
whole-scene SAR augmentations from the authoritative training split.
Validation/test data are never read.

Default: generate 20 pilot images.
For a later full run, use --count 928 --output-name final, after pilot review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


ROOT_DEFAULT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
SPLIT_DEFAULT = Path("datasets/final_dataset_972_split")
OUTPUT_DEFAULT = Path("datasets/synthetic_928_v1/pilot")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_yolo_labels(path: Path) -> list[list[float]]:
    rows: list[list[float]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        p = line.split()
        if len(p) != 5:
            raise ValueError(f"{path.name}:{line_no}: expected 5 fields")
        cls = int(p[0])
        x, y, w, h = map(float, p[1:])
        if cls != 0 or not all(np.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"{path.name}:{line_no}: invalid class/coordinates")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path.name}:{line_no}: box outside normalized bounds")
        rows.append([cls, x, y, w, h])
    if not rows:
        raise ValueError(f"No ship annotations in {path}")
    return rows


def transform_boxes(boxes: list[list[float]], flip_h: bool, flip_v: bool, k_ccw: int):
    out = []
    for cls, x, y, w, h in boxes:
        if flip_h:
            x = 1.0 - x
        if flip_v:
            y = 1.0 - y
        for _ in range(k_ccw % 4):
            # 90-degree counter-clockwise image rotation:
            # (x, y, w, h) -> (y, 1-x, h, w)
            x, y, w, h = y, 1.0 - x, h, w
        out.append([cls, x, y, w, h])
    return out


def sar_intensity_transform(gray: Image.Image, rng: random.Random, np_rng: np.random.Generator):
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    # Mild multiplicative speckle-like perturbation, not a physical SAR simulator.
    speckle_shape = rng.choice([20.0, 30.0, 45.0])
    speckle = np_rng.gamma(shape=speckle_shape, scale=1.0 / speckle_shape, size=arr.shape)
    arr = arr * speckle

    gain = rng.uniform(0.92, 1.08)
    offset = rng.uniform(-0.025, 0.025)
    gamma = rng.uniform(0.92, 1.08)
    arr = np.clip(arr * gain + offset, 0.0, 1.0)
    arr = np.power(arr, gamma)

    if rng.random() < 0.35:
        sigma = rng.uniform(0.001, 0.004)
        arr += np_rng.normal(0.0, sigma, size=arr.shape)

    arr = np.clip(arr, 0.0, 1.0)
    return Image.fromarray(np.round(arr * 255).astype(np.uint8), mode="L")


def make_augmented(image_path: Path, boxes, seed: int):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    image = Image.open(image_path).convert("L")
    flip_h = rng.random() < 0.5
    flip_v = rng.random() < 0.25
    k_ccw = rng.randrange(4)

    if flip_h:
        image = ImageOps.mirror(image)
    if flip_v:
        image = ImageOps.flip(image)
    if k_ccw == 1:
        image = image.transpose(Image.Transpose.ROTATE_90)
    elif k_ccw == 2:
        image = image.transpose(Image.Transpose.ROTATE_180)
    elif k_ccw == 3:
        image = image.transpose(Image.Transpose.ROTATE_270)

    transformed_boxes = transform_boxes(boxes, flip_h, flip_v, k_ccw)
    image = sar_intensity_transform(image, rng, np_rng)

    w_img, h_img = image.size
    for cls, x, y, w, h in transformed_boxes:
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise RuntimeError("Transformed YOLO box outside normalized bounds")
    return image, transformed_boxes, {
        "flip_horizontal": flip_h,
        "flip_vertical": flip_v,
        "rotation_ccw_degrees": 90 * k_ccw,
        "intensity_gain": "random mild",
        "speckle_perturbation": "multiplicative gamma approximation",
        "output_width": w_img,
        "output_height": h_img,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--split-dir", type=Path, default=SPLIT_DEFAULT)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    if args.count <= 0:
        raise SystemExit("--count must be positive")

    split = args.root / args.split_dir
    train_images = split / "train" / "images"
    train_labels = split / "train" / "labels"
    if not train_images.is_dir() or not train_labels.is_dir():
        raise FileNotFoundError(
            "Expected authoritative split at "
            f"{train_images} and {train_labels}. "
            "Do not substitute root-level train/val folders."
        )

    image_files = sorted(
        p for p in train_images.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    pairs = []
    for img in image_files:
        lab = train_labels / f"{img.stem}.txt"
        if lab.is_file():
            pairs.append((img, lab))
    if len(pairs) != 676:
        raise RuntimeError(
            f"Expected 676 authoritative training image/label pairs; found {len(pairs)}. "
            "No output generated."
        )

    out = args.root / args.output_dir
    image_out = out / "images"
    label_out = out / "labels"
    manifest_out = out / "manifests"
    for p in (image_out, label_out, manifest_out):
        p.mkdir(parents=True, exist_ok=True)
        if any(p.iterdir()):
            raise RuntimeError(f"Refusing to overwrite non-empty output directory: {p}")

    rng = random.Random(args.seed)
    records = []
    used_output_hashes = set()

    for i in range(args.count):
        source_img, source_lab = pairs[i % len(pairs)]
        boxes = read_yolo_labels(source_lab)
        attempt = 0
        while True:
            sample_seed = args.seed + i * 1009 + attempt
            aug, aug_boxes, transform = make_augmented(source_img, boxes, sample_seed)
            name = f"s2shipnet_aug_{i+1:04d}.png"
            out_img = image_out / name
            temp_hash = hashlib.sha256(np.asarray(aug).tobytes()).hexdigest()
            if temp_hash not in used_output_hashes:
                used_output_hashes.add(temp_hash)
                break
            attempt += 1
            if attempt > 20:
                raise RuntimeError(f"Could not create unique augmentation for index {i+1}")

        aug.save(out_img, format="PNG")
        out_lab = label_out / f"{Path(name).stem}.txt"
        with out_lab.open("w", encoding="utf-8", newline="\n") as f:
            for cls, x, y, w, h in aug_boxes:
                f.write(f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")

        records.append({
            "synthetic_id": f"SYN{i+1:04d}",
            "image": str(out_img),
            "label": str(out_lab),
            "source_image": str(source_img),
            "source_label": str(source_lab),
            "source_sha256": sha256_file(source_img),
            "output_sha256": sha256_file(out_img),
            "seed": sample_seed,
            "number_of_boxes": len(aug_boxes),
            "method": "whole-scene label-preserving SAR augmentation",
            "transform": json.dumps(transform, sort_keys=True),
        })

    manifest = manifest_out / "augmentation_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    report = {
        "requested_count": args.count,
        "generated_count": len(records),
        "authoritative_training_pairs": len(pairs),
        "seed": args.seed,
        "method": "whole-scene label-preserving SAR augmentation",
        "is_ship_cut_paste_compositing": False,
        "validation_used": False,
        "test_used": False,
        "source_dataset_modified": False,
        "note": (
            "This pilot creates augmented whole SAR scenes, not new independent acquisitions "
            "and not ship-background copy-paste composites. Evaluate visual realism and "
            "generalization before scaling to 928."
        ),
        "manifest": str(manifest),
    }
    report_path = manifest_out / "generation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("PILOT GENERATION COMPLETE")
    print("Generated images:", len(records))
    print("Training source pairs:", len(pairs))
    print("Validation/test used: NO")
    print("Original dataset modified: NO")
    print("Output:", out)
    print("Manifest:", manifest)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
