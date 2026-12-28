from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\PythonProjects\S2-ShipNet-Code")

MASTER = ROOT / "results/background_training_review_v2/pending_review_round2/FINAL_MASTER_RECONCILIATION_20261224_225024"

df = pd.read_csv(
    MASTER / "final_approved_backgrounds.csv"
)

print("\n===== APPROVAL HISTORY =====")

for col in [
    "manual_status",
    "decision",
    "original_decision",
    "final_decision",
    "decision_source"
]:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False).to_string())

print("\n===== BACKGROUND SUITABILITY METRICS =====")

metrics = MASTER / "background_suitability_audit/background_suitability_metrics.csv"

if metrics.exists():
    m = pd.read_csv(metrics)
    print("Records:", len(m))
    print(m.describe(include="all").to_string())
else:
    print("Metrics file missing.")

print("\n===== APPROVAL VERIFICATION COMPLETE =====")
