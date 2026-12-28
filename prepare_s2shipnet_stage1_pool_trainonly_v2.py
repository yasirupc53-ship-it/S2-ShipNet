from pathlib import Path
import csv
import hashlib
import json
import math
from PIL import Image

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
REAL_ROOT = ROOT / "datasets" / "final_dataset_972_split"
SYN_ROOT = ROOT / "datasets" / "synthetic_928_v1"
OUT = ROOT / "datasets" / "stage1_pretraining_trainonly_v2"

REAL_SPLITS = {"train": 676, "val": 149, "test": 147}
SYN_BATCHES = {"pilot": 20, "batch_908": 908}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def fail(message):
    raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def images_in(folder):
    if not folder.is_dir():
        fail(f"Missing directory: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def validate_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.size, image.mode
    except Exception as exc:
        fail(f"Unreadable image {path}: {exc}")


def validate_yolo_label(path):
    if not path.is_file():
        fail(f"Missing label: {path}")
    boxes = 0
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            fail(f"Malformed YOLO label {path}:{line_number}")
        try:
            cls, cx, cy, width, height = map(float, values)
        except ValueError:
            fail(f"Non-numeric YOLO label {path}:{line_number}")
        if not all(math.isfinite(v) for v in (cls, cx, cy, width, height)):
            fail(f"Non-finite YOLO label {path}:{line_number}")
        if cls != 0:
            fail(f"Unexpected class ID {cls} in {path}:{line_number}")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            fail(f"Out-of-range YOLO box in {path}:{line_number}")
        eps = 1e-7
        if (
            cx - width / 2 < -eps or cy - height / 2 < -eps
            or cx + width / 2 > 1 + eps or cy + height / 2 > 1 + eps
        ):
            fail(f"YOLO box extends outside image in {path}:{line_number}")
        boxes += 1
    return boxes


def is_inside(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def main():
    # Never overwrite an earlier pool or manifest.
    if OUT.exists():
        fail(f"Output already exists; refusing to overwrite: {OUT}")

    records = []
    all_hashes = {}

    # Validate the original split counts, but add TRAIN images only.
    split_files = {}
    for split, expected in REAL_SPLITS.items():
        image_dir = REAL_ROOT / split / "images"
        label_dir = REAL_ROOT / split / "labels"
        files = images_in(image_dir)
        labels = sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        if len(files) != expected or len(labels) != expected:
            fail(
                f"Real {split}: expected {expected} image/label pairs; "
                f"found {len(files)}/{len(labels)}"
            )
        if {p.stem for p in files} != {p.stem for p in labels}:
            fail(f"Real {split}: image/label stem mismatch")
        split_files[split] = files

    # Check image hashes across all real partitions, but only add train
    # images to the Stage 1 pool.
    for split, files in split_files.items():
        for image_path in files:
            size, mode = validate_image(image_path)
            digest = sha256(image_path)
            if digest in all_hashes:
                fail(f"Duplicate real image content: {image_path} and {all_hashes[digest]}")
            all_hashes[digest] = image_path
            if split != "train":
                continue
            label_path = REAL_ROOT / "train" / "labels" / f"{image_path.stem}.txt"
            boxes = validate_yolo_label(label_path)
            records.append({
                "record_id": f"REAL_TRAIN_{image_path.stem}",
                "source_type": "real",
                "source_split": "train",
                "image_path": str(image_path),
                "label_path": str(label_path),
                "sha256": digest,
                "width": size[0],
                "height": size[1],
                "mode": mode,
                "number_of_boxes": boxes,
                "label_used_for_stage1": "NO",
            })

    # Validate all synthetic images and their provenance. Every source must
    # resolve inside the authoritative REAL training images directory.
    authoritative_train_images = (REAL_ROOT / "train" / "images").resolve()
    synthetic_total = 0

    for batch, expected in SYN_BATCHES.items():
        batch_root = SYN_ROOT / batch
        image_dir = batch_root / "images"
        label_dir = batch_root / "labels"
        manifest_path = batch_root / "manifests" / "augmentation_manifest.csv"

        files = images_in(image_dir)
        labels = sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []
        if len(files) != expected or len(labels) != expected:
            fail(
                f"Synthetic {batch}: expected {expected} image/label pairs; "
                f"found {len(files)}/{len(labels)}"
            )
        if {p.stem for p in files} != {p.stem for p in labels}:
            fail(f"Synthetic {batch}: image/label stem mismatch")
        if not manifest_path.is_file():
            fail(f"Missing synthetic provenance manifest: {manifest_path}")

        with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
            manifest_rows = list(csv.DictReader(stream))
        if len(manifest_rows) != expected:
            fail(
                f"Synthetic {batch}: expected {expected} manifest rows, "
                f"found {len(manifest_rows)}"
            )

        manifest_by_stem = {}
        for row in manifest_rows:
            output_name = row.get("image", "")
            if output_name:
                manifest_by_stem[Path(output_name).stem] = row

        for image_path in files:
            label_path = label_dir / f"{image_path.stem}.txt"
            size, mode = validate_image(image_path)
            boxes = validate_yolo_label(label_path)
            digest = sha256(image_path)
            if digest in all_hashes:
                fail(f"Duplicate image content: {image_path} and {all_hashes[digest]}")
            all_hashes[digest] = image_path

            row = manifest_by_stem.get(image_path.stem)
            if row is None:
                # Some manifests identify outputs by a different field. Do
                # not silently assume provenance; require an unambiguous row.
                fail(
                    f"No unambiguous manifest row for synthetic image "
                    f"{image_path.name} in {manifest_path}"
                )
            source_value = row.get("source_image", "")
            if not source_value:
                fail(
                    f"Missing source_image provenance for {image_path.name} "
                    f"in {manifest_path}"
                )
            source_path = Path(source_value)
            if not source_path.is_absolute():
                source_path = (ROOT / source_path).resolve()
            if not is_inside(source_path, authoritative_train_images):
                fail(
                    f"Synthetic source is not from authoritative train/images: "
                    f"{source_value}"
                )
            if not source_path.is_file():
                fail(f"Synthetic source file does not exist: {source_path}")

            records.append({
                "record_id": f"SYN_{batch.upper()}_{image_path.stem}",
                "source_type": "synthetic",
                "source_split": "train",
                "synthetic_batch": batch,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "source_image": str(source_path),
                "sha256": digest,
                "width": size[0],
                "height": size[1],
                "mode": mode,
                "number_of_boxes": boxes,
                "label_used_for_stage1": "NO",
            })
            synthetic_total += 1

    expected_total = REAL_SPLITS["train"] + sum(SYN_BATCHES.values())
    if len(records) != expected_total or synthetic_total != 928:
        fail(
            f"Pool count mismatch: expected {expected_total} total and 928 synthetic; "
            f"found {len(records)} and {synthetic_total}"
        )

    # Create output only after all checks pass.
    OUT.mkdir(parents=True, exist_ok=False)
    manifest_out = OUT / "stage1_pretraining_manifest_trainonly.csv"
    with manifest_out.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = sorted({key for row in records for key in row})
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    report = {
        "status": "PASSED",
        "stage": "Stage 1 self-supervised pretraining pool",
        "protocol": "strict training-only; validation/test excluded",
        "real_training_images": REAL_SPLITS["train"],
        "real_validation_images_excluded": REAL_SPLITS["val"],
        "real_test_images_excluded": REAL_SPLITS["test"],
        "synthetic_training_images": synthetic_total,
        "total_pretraining_images": len(records),
        "unique_hashes_across_all_real_partitions_and_synthetic": len(all_hashes),
        "labels_consumed_by_stage1": False,
        "synthetic_sources_verified_under_train_images": True,
        "source_datasets_modified": False,
        "output_manifest": str(manifest_out),
    }
    report_out = OUT / "stage1_pretraining_pool_report_trainonly.json"
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\\n===== S2-SHIPNET STAGE 1 TRAIN-ONLY POOL =====")
    print("Status: PASSED")
    print("Real training images:", REAL_SPLITS["train"])
    print("Synthetic training images:", synthetic_total)
    print("Total Stage 1 images:", len(records))
    print("Validation images included: NO")
    print("Test images included: NO")
    print("Labels consumed by Stage 1: NO")
    print("Synthetic source provenance: VERIFIED")
    print("Original datasets modified: NO")
    print("Manifest:", manifest_out)
    print("Report:", report_out)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\\nSTAGE 1 POOL PREPARATION ABORTED:", exc)
        print("No source dataset files were modified.")
        raise
