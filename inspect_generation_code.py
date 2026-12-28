from pathlib import Path

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

files = [
    ROOT / "source/datasets/extract_ship_templates.py",
    ROOT / "source/datasets/extract_background_candidates.py",
    ROOT / "source/datasets/audit_background_integrity.py",
    ROOT / "source/datasets/audit_background_suitability.py",
    ROOT / "source/datasets/generate_final_dataset_972.py",
]

for path in files:
    print("\n" + "=" * 90)
    print("SCRIPT:", path.name)

    if not path.exists():
        print("NOT FOUND")
        continue

    content = path.read_text(encoding="utf-8-sig", errors="replace")

    print("Lines:", len(content.splitlines()))
    print(content[:12000])

print("\nSCRIPT INSPECTION COMPLETE")
