from pathlib import Path
from collections import defaultdict
import hashlib
import csv

ROOTS = [
    Path(r"C:\PythonProjects\S2-ShipNet-Code\datasets"),
    Path(r"C:\Users\DELL\Downloads"),
    Path(r"C:\Users\DELL\PycharmProjects\S2-ShipNet-Code\datasets"),
]

EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
EXCLUDE = {".venv", "venv", "__pycache__", ".git", "results"}

records = []

for root in ROOTS:
    if not root.exists():
        continue

    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue

        try:
            if any(p in EXCLUDE for p in folder.parts):
                continue

            files = [
                f for f in folder.iterdir()
                if f.is_file() and f.suffix.lower() in EXT
            ]

            if not files:
                continue

            hashes = {}
            for f in files:
                digest = hashlib.sha256(f.read_bytes()).hexdigest()
                hashes.setdefault(digest, []).append(f.name)

            unique = len(hashes)
            derived = any(
                x in str(folder).lower()
                for x in ["final_dataset_972", "stage2_synthetic_sar"]
            )

            records.append({
                "folder": str(folder),
                "image_count": len(files),
                "unique_images": unique,
                "duplicate_files": len(files) - unique,
                "derived_or_augmented_path": derived,
                "extensions": ",".join(sorted({
                    f.suffix.lower() for f in files
                }))
            })

        except (PermissionError, OSError):
            continue

records.sort(key=lambda x: x["image_count"], reverse=True)

out = Path(r"C:\PythonProjects\S2-ShipNet-Code")
report = out / "real_image_source_inventory.csv"

with report.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\nIMAGE SOURCE INVENTORY")
print("=" * 90)

for r in records[:35]:
    print(
        f'{r["image_count"]:5} images | '
        f'{r["unique_images"]:5} unique | '
        f'{r["duplicate_files"]:4} duplicates | '
        f'{r["folder"]}'
    )

print("\nFolders containing exactly 972 images:")
for r in records:
    if r["image_count"] == 972:
        print(r)

print("\nREPORT:", report)
