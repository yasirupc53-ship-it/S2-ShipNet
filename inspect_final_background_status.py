from pathlib import Path
import pandas as pd

root = Path(r"C:\PythonProjects\S2-ShipNet-Code")

base = root / "results/background_training_review_v2/pending_review_round2/FINAL_MASTER_RECONCILIATION_POST_REVIEW_20261224_230202"

print("\n========== BACKGROUND MANIFESTS ==========")

for name in [
    "final_approved_backgrounds_v2.csv",
    "final_master_background_inventory_v2.csv",
    "final_rejected_backgrounds_v2.csv"
]:
    p = base / name
    df = pd.read_csv(p)

    print("\nFILE:", name)
    print("Records:", len(df))
    print("Columns:", list(df.columns))

    for col in ["final_decision", "decision", "manual_status"]:
        if col in df.columns:
            print(col, df[col].value_counts(dropna=False).to_dict())

    if "image_path" in df.columns:
        print("Existing image paths:",
              sum(Path(x).is_file() for x in df["image_path"].dropna()))
        print("Missing image paths:",
              sum(not Path(x).is_file() for x in df["image_path"].dropna()))

print("\n========== RECONCILIATION REPORT ==========")
print((base / "reconciliation_audit.txt").read_text())

print("\n========== PLACEMENT OUTPUT DIRECTORIES ==========")

for p in root.joinpath("results").rglob("*"):
    if p.is_dir() and (
        p.name.startswith("placement_safety_v3_")
        or p.name.startswith("placement_validation_v4_")
    ):
        print("\nDIRECTORY:", p)
        for f in sorted(p.iterdir()):
            print(" ", f.name)

print("\nINSPECTION COMPLETE. NO FILES MODIFIED.")
