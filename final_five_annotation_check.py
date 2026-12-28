import pandas as pd
from pathlib import Path

root = Path(r"C:\PythonProjects\S2-ShipNet-Code")

manifest = pd.read_csv(
    root / "datasets/manifests/ship_template_manifest.csv"
)

ids = ["T00165", "T00276", "T00330", "T00470", "T00487"]

rows = manifest[manifest["template_id"].isin(ids)]

columns = [
    "template_id",
    "template_file",
    "parent_image",
    "source_label",
    "source_line",
    "crop_left",
    "crop_top",
    "crop_right",
    "crop_bottom",
    "ship_center_x_local",
    "ship_center_y_local",
    "ship_width_local",
    "ship_height_local"
]

print("FINAL FIVE ANNOTATION RECORDS")
print("=" * 70)
print(rows[columns].to_string(index=False))

print("\nRecords found:", len(rows))
print("Unique template IDs:", rows["template_id"].nunique())
