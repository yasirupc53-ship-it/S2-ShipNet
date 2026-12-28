from pathlib import Path

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

scripts = [
    "source/datasets/audit_placement_safety_v3.py",
    "source/datasets/validate_placement_v4.py",
    "source/datasets/select_pilot_replacements.py",
    "source/datasets/audit_approved_backgrounds_v2.py",
    "source/datasets/extract_ship_templates.py",
]

for relative in scripts:
    path = ROOT / relative

    print("\n" + "=" * 85)
    print("SCRIPT:", relative)

    if not path.exists():
        print("NOT FOUND")
        continue

    lines = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    ).splitlines()

    print("Total lines:", len(lines))

    for i, line in enumerate(lines[:250], 1):
        print(f"{i:04d}: {line}")

print("\nINSPECTION ONLY: NO FILES MODIFIED")
