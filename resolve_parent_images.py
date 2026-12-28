from pathlib import Path
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
MANIFEST = ROOT / "datasets" / "manifests" / "ship_template_manifest.csv"

if not MANIFEST.exists():
    raise FileNotFoundError(MANIFEST)

with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

print("MANIFEST RECORDS:", len(records))

if not records:
    raise RuntimeError("Manifest is empty.")

print("COLUMNS:", list(records[0].keys()))

# Build a filename index of existing images.
extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
excluded = {"__pycache__", ".git", ".venv", "venv"}

index = {}

for base in [ROOT / "datasets", ROOT / "source"]:
    if not base.exists():
        continue

    for p in base.rglob("*"):
        if not p.is_file():
            continue
        if any(part in excluded for part in p.parts):
            continue
        if p.suffix.lower() not in extensions:
            continue

        index.setdefault(p.name.casefold(), []).append(str(p.resolve()))

# Resolve parent images.
parent_names = sorted({
    r["parent_image"] for r in records
    if r.get("parent_image")
})

parent_rows = []

for name in parent_names:
    matches = index.get(Path(name).name.casefold(), [])

    parent_rows.append({
        "parent_image": name,
        "match_count": len(matches),
        "status": (
            "FOUND_UNIQUE" if len(matches) == 1
            else "NOT_FOUND" if len(matches) == 0
            else "MULTIPLE_MATCHES"
        ),
        "matched_paths": " | ".join(matches)
    })

# Resolve templates.
template_names = sorted({
    r["template_file"] for r in records
    if r.get("template_file")
})

template_rows = []

for name in template_names:
    matches = index.get(Path(name).name.casefold(), [])

    template_rows.append({
        "template_file": name,
        "match_count": len(matches),
        "status": (
            "FOUND_UNIQUE" if len(matches) == 1
            else "NOT_FOUND" if len(matches) == 0
            else "MULTIPLE_MATCHES"
        ),
        "matched_paths": " | ".join(matches)
    })

def save_csv(path, rows):
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

parent_out = ROOT / "parent_image_resolution_audit.csv"
template_out = ROOT / "template_file_resolution_audit.csv"

save_csv(parent_out, parent_rows)
save_csv(template_out, template_rows)

print("\n========== PARENT RESOLUTION ==========")
print("Unique parent filenames:", len(parent_rows))

for status in ["FOUND_UNIQUE", "NOT_FOUND", "MULTIPLE_MATCHES"]:
    count = sum(r["status"] == status for r in parent_rows)
    print(status, count)

print("\n========== TEMPLATE RESOLUTION ==========")
print("Unique template filenames:", len(template_rows))

for status in ["FOUND_UNIQUE", "NOT_FOUND", "MULTIPLE_MATCHES"]:
    count = sum(r["status"] == status for r in template_rows)
    print(status, count)

print("\nFIRST 20 PARENT RESULTS:")
for r in parent_rows[:20]:
    print(r["status"], r["parent_image"], r["matched_paths"])

print("\nREPORTS CREATED:")
print(parent_out)
print(template_out)
