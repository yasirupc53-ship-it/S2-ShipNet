import sys
import json
import shutil
from pathlib import Path
from collections import Counter

from s2shipnet_stage1_architecture_v2.scripts.data import (
    read_pool, sha256
)
from ultralytics import YOLO

root = Path.cwd()
run = Path(sys.argv[1]).resolve()
dataset = root / "datasets/s2shipnet_final_v2"
extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# Verify the existing training pool.
records = read_pool(root, verify_hashes=True)
expected = {sha256(r["path"]) for r in records}

counts = {}
split_hashes = {}

for split in ("train", "val", "test"):
    images = sorted(
        p for p in (dataset / split / "images").iterdir()
        if p.suffix.lower() in extensions
    )
    counts[split] = len(images)
    split_hashes[split] = {sha256(p) for p in images}

    assert len(split_hashes[split]) == len(images), \
        f"Duplicate images in {split}"

    if split != "test":
        for image in images:
            label = dataset / split / "labels" / \
                (image.stem + ".txt")
            assert label.is_file(), f"Missing label: {label}"

assert counts == {"train": 1604, "val": 149, "test": 147}
assert split_hashes["train"] == expected

assert not split_hashes["train"] & split_hashes["val"]
assert not split_hashes["train"] & split_hashes["test"]
assert not split_hashes["val"] & split_hashes["test"]

(run / "dataset_audit.json").write_text(
    json.dumps({"status": "PASSED", "counts": counts}, indent=2)
)

print("DATASET VERIFICATION PASSED:", counts)

# Save an independent training configuration.
yaml = run / "baseline_data.yaml"

yaml.write_text(
    f'path: {json.dumps(str(dataset))}\n'
    'train: train/images\n'
    'val: val/images\n'
    'names:\n'
    '  0: ship\n'
)

# Original pretrained YOLOv12n baseline.
model = YOLO('/mnt/c/PythonProjects/S2-ShipNet-Code/results/baseline_yolo12n/pilot/20261225T170625Z/initial_weights.pt')

weights = Path(model.ckpt_path)
assert weights.is_file()
shutil.copy2(weights, run / "initial_weights.pt")

model.train(
    data=str(yaml),
    epochs=300,
    patience=0,
    imgsz=1024,
    batch=4,
    device=0,
    workers=2,
    seed=42,
    deterministic=True,
    optimizer="AdamW",
    lr0=0.001,
    weight_decay=0.0005,
    mosaic=0.0,
    mixup=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    save=True,
    save_period=1,
    plots=True,
    project=str(run),
    name="training",
    exist_ok=False
)
