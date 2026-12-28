from pathlib import Path
from collections import Counter
import csv
import hashlib
import math
from PIL import Image
import numpy as np

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MANIFEST = ROOT / "datasets/manifests/ship_template_manifest.csv"

OUT = ROOT / "results/template_quality_inspection_v3/visual_correspondence_audit_v1"

OUT.mkdir(parents=True, exist_ok=False)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def correlation(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()

    if np.std(a) == 0 or np.std(b) == 0:
        return None

    return float(np.corrcoef(a, b)[0, 1])

manifest = read_csv(MANIFEST)

# Index all image files.
image_index = {}

for p in (ROOT / "datasets").rglob("*"):
    if p.is_file() and p.suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"
    }:
        if "results" not in p.parts and ".venv" not in p.parts:
            image_index.setdefault(p.name.casefold(), []).append(p)

# Resolve unique template files.
template_index = {}

for r in manifest:
    name = Path(r["template_file"]).name.casefold()
    matches = image_index.get(name, [])

    if len(matches) != 1:
        template_index[r["template_id"]] = None
    else:
        template_index[r["template_id"]] = matches[0]

# Resolve parents using the manifest SHA-256.
parent_index = {}

for r in manifest:
    name = Path(r["parent_image"]).name.casefold()
    expected = r["parent_sha256"].strip().lower()

    if (r["parent_image"], expected) in parent_index:
        continue

    matches = []

    for candidate in image_index.get(name, []):
        if sha256(candidate).lower() == expected:
            matches.append(candidate)

    parent_index[(r["parent_image"], expected)] = (
        matches[0] if len(matches) == 1 else None
    )

results = []

for i, r in enumerate(manifest, 1):

    tid = r["template_id"]
    template_path = template_index[tid]

    parent_path = parent_index.get((
        r["parent_image"],
        r["parent_sha256"].strip().lower()
    ))

    result = {
        "template_id": tid,
        "template_file": r["template_file"],
        "parent_image": r["parent_image"],
        "template_dimensions": "",
        "parent_crop_dimensions": "",
        "template_unique": template_path is not None,
        "parent_hash_verified": parent_path is not None,
        "exact_pixel_match": False,
        "best_mae": "",
        "best_correlation": "",
        "best_resampling": "",
        "status": "ERROR"
    }

    if template_path is None or parent_path is None:
        result["status"] = "SOURCE_RESOLUTION_FAILED"
        results.append(result)
        continue

    try:
        with Image.open(template_path) as im:
            template = im.convert("L")

        with Image.open(parent_path) as im:
            parent = im.convert("L")

        cl = int(r["crop_left"])
        ct = int(r["crop_top"])
        cr = int(r["crop_right"])
        cb = int(r["crop_bottom"])

        if not (0 <= cl < cr <= parent.width and
                0 <= ct < cb <= parent.height):
            raise ValueError("Invalid parent crop coordinates")

        crop = parent.crop((cl, ct, cr, cb))

        result["template_dimensions"] = str(template.size)
        result["parent_crop_dimensions"] = str(crop.size)

        # Compare original pixels when dimensions match.
        candidates = []

        if template.size == crop.size:
            candidates.append(("ORIGINAL_SIZE", crop))

        # Test common resizing methods without modifying source files.
        for method_name, method in [
            ("NEAREST", Image.Resampling.NEAREST),
            ("BILINEAR", Image.Resampling.BILINEAR),
            ("BICUBIC", Image.Resampling.BICUBIC),
            ("LANCZOS", Image.Resampling.LANCZOS)
        ]:
            resized = crop.resize(template.size, method)
            candidates.append((method_name, resized))

        target = np.asarray(template, dtype=np.float64)

        best_mae = None
        best_corr = None
        best_method = None
        exact = False

        for method_name, candidate in candidates:
            arr = np.asarray(candidate, dtype=np.float64)

            mae = float(np.mean(np.abs(target - arr)))
            corr = correlation(target, arr)

            if np.array_equal(
                np.asarray(template),
                np.asarray(candidate)
            ):
                exact = True

            if best_mae is None or mae < best_mae:
                best_mae = mae
                best_corr = corr
                best_method = method_name

        result["exact_pixel_match"] = exact
        result["best_mae"] = best_mae
        result["best_correlation"] = (
            best_corr if best_corr is not None else ""
        )
        result["best_resampling"] = best_method

        # Diagnostic classification only, not automatic rejection.
        if exact:
            result["status"] = "EXACT_PIXEL_MATCH"
        elif best_corr is not None and best_corr >= 0.98:
            result["status"] = "HIGH_SIMILARITY_REVIEW"
        elif best_corr is not None and best_corr >= 0.90:
            result["status"] = "MODERATE_SIMILARITY_REVIEW"
        else:
            result["status"] = "LOW_SIMILARITY_REVIEW"

    except Exception as e:
        result["status"] = "ERROR: " + str(e)

    results.append(result)

    if i % 100 == 0:
        print(f"Compared {i}/{len(manifest)} templates")

report = OUT / "visual_correspondence_report_826.csv"

with report.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

counts = Counter(r["status"] for r in results)

print("\n===== VISUAL CORRESPONDENCE SUMMARY =====")
print("Total templates:", len(results))

for status, count in counts.items():
    print(status, ":", count)

print("\nREPORT:", report)
print("Original templates modified: NO")
print("Original parent images modified: NO")
print("Original labels modified: NO")
print("Original manifest modified: NO")
