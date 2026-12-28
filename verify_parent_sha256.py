from pathlib import Path
import csv
import hashlib

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MANIFEST = ROOT / "datasets" / "manifests" / "ship_template_manifest.csv"

PENDING = (
    Path.home() / "Downloads" /
    "parent_scene_verification_review_package_extracted" /
    "parent_scene_verification_33_report.csv"
)

OUTPUT = ROOT / "parent_sha256_verification_33.csv"

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = read_csv(MANIFEST)
pending = read_csv(PENDING)

manifest_by_id = {r["template_id"]: r for r in manifest}

# Index candidate images by filename.
index = {}

for base in [ROOT / "datasets", ROOT / "source"]:
    if not base.exists():
        continue

    for p in base.rglob("*"):
        if not p.is_file():
            continue

        if p.suffix.lower() not in {
            ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"
        }:
            continue

        if any(x in p.parts for x in [
            ".venv", "venv", "__pycache__", ".git"
        ]):
            continue

        index.setdefault(p.name.casefold(), []).append(p)

results = []

for item in pending:
    tid = item["template_id"]
    m = manifest_by_id.get(tid)

    if m is None:
        results.append({
            "template_id": tid,
            "status": "TEMPLATE_ID_NOT_IN_MANIFEST"
        })
        continue

    filename = Path(m["parent_image"]).name
    expected = m["parent_sha256"].strip().lower()

    candidates = index.get(filename.casefold(), [])
    matches = []

    for candidate in candidates:
        actual = sha256(candidate)

        if actual.lower() == expected:
            matches.append(str(candidate.resolve()))

    if len(matches) == 1:
        status = "EXACT_HASH_UNIQUE"
    elif len(matches) > 1:
        status = "EXACT_HASH_MULTIPLE_COPIES"
    elif not candidates:
        status = "SOURCE_FILENAME_NOT_FOUND"
    else:
        status = "HASH_MISMATCH"

    results.append({
        "template_id": tid,
        "manifest_parent_filename": filename,
        "manifest_parent_sha256": expected,
        "candidate_count": len(candidates),
        "exact_hash_match_count": len(matches),
        "status": status,
        "verified_source_paths": " | ".join(matches)
    })

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n===== SHA256 VERIFICATION RESULTS =====")
print("Pending templates:", len(results))

from collections import Counter
counts = Counter(r["status"] for r in results)

for status, count in counts.items():
    print(status, count)

print("\nUNIQUE ORIGINAL PARENT SCENES:",
      len(set(r.get("manifest_parent_filename", "")
              for r in results)))

print("\nFIRST 15 RESULTS:")
for r in results[:15]:
    print(
        r["template_id"],
        r.get("manifest_parent_filename"),
        r["status"],
        r.get("verified_source_paths", "")
    )

print("\nREPORT SAVED:", OUTPUT)
