"""Strict, read-only Stage 1 pool access. No label files are opened."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re

import numpy as np
from PIL import Image

POOL = Path("datasets/stage1_pretraining_trainonly_v2")
MANIFEST = POOL / "stage1_pretraining_manifest_trainonly.csv"
REPORT = POOL / "stage1_pretraining_pool_report_trainonly.json"
REAL = Path("datasets/final_dataset_972_split/train/images")
SYN = Path("datasets/synthetic_928_v1")
EXPECTED = {"real": 676, "pilot": 20, "batch_908": 908}
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_image(value, root):
    """Rebase original Windows project paths to supplied local project root."""
    root = Path(root).resolve()
    value = str(value).strip()
    if not value:
        raise ValueError("Empty image path.")
    win = PureWindowsPath(value)
    if win.drive:
        parts = win.parts[1:]
        matches = [i for i, p in enumerate(parts) if p.casefold() == "s2-shipnet-code"]
        if len(matches) != 1:
            raise ValueError(f"Unexpected Windows project path: {value}")
        path = root.joinpath(*parts[matches[0] + 1:])
    else:
        path = Path(value.replace("\\", "/"))
        if not path.is_absolute():
            path = root / path
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside project: {value}")
    return path


def read_pool(root, verify_hashes=True):
    root = Path(root).resolve()
    report = json.loads((root / REPORT).read_text(encoding="utf-8-sig"))
    required = {"status": "PASSED", "real_training_images": 676,
        "real_validation_images_excluded": 149, "real_test_images_excluded": 147,
        "synthetic_training_images": 928, "total_pretraining_images": 1604,
        "unique_hashes_across_all_real_partitions_and_synthetic": 1900,
        "labels_consumed_by_stage1": False, "synthetic_sources_verified_under_train_images": True,
        "source_datasets_modified": False}
    for key, expected in required.items():
        if report.get(key) != expected:
            raise ValueError(f"Pool report mismatch: {key}")
    with (root / MANIFEST).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    real_dir = (root / REAL).resolve()
    counts, ids, paths, hashes = Counter(), set(), set(), set()
    real_paths, sources, result = set(), [], []
    for row in rows:
        typ = row["source_type"]
        if row["source_split"] != "train" or row["label_used_for_stage1"] != "NO":
            raise ValueError("Non-training or label-consumed entry in Stage 1 pool.")
        p = resolve_image(row["image_path"], root)
        if typ == "real":
            group = "real"
            allowed = real_dir
            real_paths.add(p)
        elif typ == "synthetic":
            group = row["synthetic_batch"]
            if group not in ("pilot", "batch_908"):
                raise ValueError(f"Unknown synthetic batch {group}")
            allowed = (root / SYN / group / "images").resolve()
            src = resolve_image(row["source_image"], root)
            if src.parent != real_dir or not src.is_file():
                raise ValueError(f"Synthetic source outside real training images: {src}")
            sources.append(src)
        else:
            raise ValueError(f"Unknown source: {typ}")
        if p.parent != allowed or p.suffix.lower() not in EXTS or not p.is_file():
            raise ValueError(f"Invalid image path: {p}")
        digest = row["sha256"].lower()
        rid = row["record_id"]
        if (not rid or rid in ids or p in paths or digest in hashes
                or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError(f"Duplicate or invalid manifest record: {rid}")
        if verify_hashes and sha256(p) != digest:
            raise ValueError(f"Image hash mismatch: {p}")
        ids.add(rid); paths.add(p); hashes.add(digest); counts[group] += 1
        result.append({"path": p, "record_id": rid, "source_type": typ,
                       "width": int(row["width"]), "height": int(row["height"]),
                       "mode": row["mode"]})
    if dict(counts) != EXPECTED or len(result) != 1604:
        raise ValueError(f"Pool count mismatch: {counts}")
    if not set(sources).issubset(real_paths):
        raise ValueError("Synthetic provenance is absent from the authoritative real training rows.")
    for group, folder in [("real", real_dir), ("pilot", root / SYN / "pilot/images"),
                          ("batch_908", root / SYN / "batch_908/images")]:
        actual = {p.resolve() for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTS}
        listed = {p for p in paths if p.parent == folder.resolve()}
        if actual != listed or len(actual) != EXPECTED[group]:
            raise ValueError(f"Manifest does not exactly cover {folder}")
    return result


def load_array(record, size):
    """Convert intensity to [0,1], then bilinear resize, without image augmentation."""
    with Image.open(record["path"]) as im:
        if im.size != (record["width"], record["height"]) or im.mode != record["mode"]:
            raise ValueError(f"Image metadata differs from manifest: {record['path']}")
        if im.mode == "L":
            a = np.asarray(im, dtype=np.float32) / 255.0
        elif im.mode in ("RGB", "RGBA", "P"):
            a = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        elif im.mode.startswith("I;16") or im.mode == "I":
            a = np.asarray(im, dtype=np.float32)
            if a.min() < 0 or a.max() > 65535:
                raise ValueError(f"Unsupported integer intensity range: {record['path']}")
            a = a / 65535.0
        else:
            raise ValueError(f"Unsupported SAR image mode: {im.mode}")
    resized = Image.fromarray(a).resize((size, size), Image.Resampling.BILINEAR)
    arr = np.array(resized, dtype=np.float32, copy=True)[None, :, :]
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
        raise ValueError("Invalid normalized image intensity.")
    return arr


class Stage1Dataset:
    def __init__(self, records, size):
        self.records = records
        self.size = size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch
        r = self.records[i]
        return torch.from_numpy(load_array(r, self.size)), r["record_id"]
