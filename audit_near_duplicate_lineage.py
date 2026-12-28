from pathlib import Path
import csv
import hashlib
from PIL import Image

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
DATA = ROOT / "datasets/final_dataset_972_split"
RESULTS = ROOT / "results/template_quality_inspection_v3/near_duplicate_audit_v1"

CANDIDATES = RESULTS / "near_duplicate_candidates.csv"
SPLIT_MANIFEST = DATA / "split_manifest.csv"
GEN_MANIFEST = ROOT / "datasets/final_dataset_972/manifests/generation_manifest.csv"

OUT = ROOT / "results/template_quality_inspection_v3/near_duplicate_visual_review_v1"
OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

pairs = read_csv(CANDIDATES)
split = read_csv(SPLIT_MANIFEST)
generation = read_csv(GEN_MANIFEST)

split_lookup = {
    (r["partition"], r["image"]): r for r in split
}
gen_lookup = {r["image"]: r for r in generation}

report = []

for pair_no, pair in enumerate(pairs, 1):

    print(f"\nPAIR {pair_no}")
    print("=" * 65)

    for side in ["a", "b"]:

        partition = pair[f"split_{side}"]
        filename = pair[f"image_{side}"]

        path = DATA / partition / "images" / filename

        if not path.is_file():
            print("MISSING:", path)
            continue

        s = split_lookup.get((partition, filename), {})
        g = gen_lookup.get(filename, {})

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        with Image.open(path) as im:
            pixel_hash = hashlib.sha256(
                im.convert("L").tobytes()
            ).hexdigest()
            dimensions = im.size

        record = {
            "pair": pair_no,
            "partition": partition,
            "image": filename,
            "parent": s.get("parent", ""),
            "transformation": s.get("transformation", ""),
            "generation_parent": g.get("parent", ""),
            "source": g.get("source", ""),
            "dimensions": str(dimensions),
            "file_sha256": file_hash,
            "pixel_sha256": pixel_hash,
            "dhash_distance": pair.get("dhash_distance", "")
        }

        report.append(record)

        for key, value in record.items():
            if key not in ["file_sha256", "pixel_sha256"]:
                print(f"{key}: {value}")

    if len(report) >= 2:
        print("Pair comparison completed.")

output = OUT / "near_duplicate_parent_lineage_audit.csv"

if report:
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)

print("\n" + "=" * 65)
print("PARENT LINEAGE AUDIT COMPLETE")
print("Records:", len(report))
print("Report:", output)
print("Original files modified: NO")
print("Original manifests modified: NO")
