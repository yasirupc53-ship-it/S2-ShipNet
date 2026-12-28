from pathlib import Path

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

folders = [
    ROOT / "datasets/final_dataset_972",
    ROOT / "datasets/final_dataset_972_split",
    ROOT / "datasets/imported_sstd",
    ROOT / "datasets/manifests"
]

for folder in folders:
    print("\n" + "=" * 70)
    print("FOLDER:", folder)

    if not folder.exists():
        print("NOT FOUND")
        continue

    for item in sorted(folder.iterdir()):
        if item.is_dir():
            files = sum(1 for p in item.rglob("*") if p.is_file())
            print(f"DIRECTORY: {item.name} | FILES: {files}")
        else:
            print(f"FILE: {item.name} | SIZE: {item.stat().st_size}")

print("\nPROJECT STRUCTURE INSPECTION COMPLETE")
