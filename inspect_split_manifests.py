from pathlib import Path
import csv

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

FILES = [
    ROOT / "datasets/final_dataset_972_split/split_manifest.csv",
    ROOT / "datasets/final_dataset_972_split/parent_partition.csv",
    ROOT / "datasets/final_dataset_972/manifests",
    ROOT / "datasets/manifests/s2shipnet_parent_group_manifest.csv",
]

def inspect_csv(path):
    print("\n" + "=" * 85)
    print("FILE:", path)

    if not path.exists():
        print("NOT FOUND")
        return

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print("Records:", len(rows))
    print("Columns:", reader.fieldnames)

    if not rows:
        return

    for col in reader.fieldnames:
        values = [r.get(col, "") for r in rows]
        unique = set(values)

        if len(unique) <= 30:
            print(f"\n{col}:", dict(
                sorted(
                    __import__("collections").Counter(values).items()
                )
            ))

    print("\nFIRST 5 RECORDS:")
    for r in rows[:5]:
        print(r)

for item in FILES:
    if item.is_dir():
        for csv_file in sorted(item.glob("*.csv")):
            inspect_csv(csv_file)
    else:
        inspect_csv(item)

print("\nMANIFEST INSPECTION COMPLETE")
print("No original files modified.")
