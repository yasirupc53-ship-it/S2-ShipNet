from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

BASE = ROOT / "results/background_training_review_v2/pending_review_round2/FINAL_MASTER_RECONCILIATION_POST_REVIEW_20261224_230202"

folders = [
    BASE / "placement_safety_v3_20261224_233449",
    BASE / "placement_validation_v4_20261224_234034"
]

for folder in folders:
    print("\n" + "=" * 85)
    print("FOLDER:", folder.name)

    for report in folder.glob("*report.txt"):
        print("\nREPORT:", report.name)
        print(report.read_text(encoding="utf-8-sig", errors="replace"))

    for csv_file in folder.glob("*.csv"):
        df = pd.read_csv(csv_file)

        print("\nCSV:", csv_file.name)
        print("Records:", len(df))
        print("Columns:", list(df.columns))

        for col in df.columns:
            if any(k in col.lower() for k in [
                "status", "decision", "suitab",
                "placement", "safe", "valid"
            ]):
                print("\n", col)
                print(df[col].value_counts(dropna=False).head(20))

        print("\nFIRST 5 RECORDS:")
        print(df.head().to_string(index=False))

    for sub in ["footprint_suitability", "hard_exclusion_masks"]:
        p = folder / sub
        if p.exists():
            files = [x for x in p.rglob("*") if x.is_file()]
            print(f"\n{sub}: {len(files)} files")
            for f in files[:8]:
                print(" ", f.name)

print("\nINSPECTION COMPLETE. NO FILES MODIFIED.")
