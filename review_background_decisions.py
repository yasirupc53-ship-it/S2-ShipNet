import csv
from pathlib import Path

PROJECT = Path(r"C:\PythonProjects\S2-ShipNet-Code")
FOLDER = PROJECT / "results/template_quality_inspection_v3/background_detailed_review_13"

INPUT = FOLDER / "detailed_review_manifest.csv"
OUTPUT = FOLDER / "background_detailed_review_decisions_v1.csv"

decisions = {
    "background_00082_19_128.png": ("PROVISIONAL_CANDIDATE", "Relatively uniform texture"),
    "background_00083_19_128.png": ("PROVISIONAL_CANDIDATE", "Relatively uniform texture"),
    "background_00169_26_256.png": ("PROVISIONAL_CANDIDATE", "Suitable-looking central texture"),
    "background_00140_24_192.png": ("CONDITIONAL", "Bright scattered points require masking"),
    "background_00141_24_192.png": ("CONDITIONAL", "Bright scattered points require masking"),
    "background_00244_33_128.png": ("CONDITIONAL", "Possible bright scattering"),
    "background_00593_73_192.png": ("CONDITIONAL", "Low intensity; contrast compatibility check"),
    "background_00004_0_128.png": ("REJECT", "Strong linear scattering"),
    "background_00027_11_128.png": ("REJECT", "Bright edge scattering"),
    "background_00101_21_128.png": ("REJECT", "Vertical bright structure"),
    "background_00107_21_192.png": ("REJECT", "Linear scattering"),
    "background_00162_26_128.png": ("REJECT", "Bright boundary structure"),
    "background_00172_27_128.png": ("REJECT", "Bright boundary structures"),
}

if not INPUT.exists():
    raise FileNotFoundError(f"Manifest not found: {INPUT}")

with INPUT.open("r", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 13:
    raise ValueError(f"Expected 13 records, found {len(rows)}")

for row in rows:
    name = row["filename"]
    if name not in decisions:
        raise ValueError(f"Unreviewed filename: {name}")
    row["decision"], row["review_reason"] = decisions[name]

fields = list(rows[0].keys())
for field in ("decision", "review_reason"):
    if field not in fields:
        fields.append(field)

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("BACKGROUND DECISION MANIFEST CREATED")
print("Records:", len(rows))
for status in ("PROVISIONAL_CANDIDATE", "CONDITIONAL", "REJECT"):
    print(status, sum(r["decision"] == status for r in rows))
print("Output:", OUTPUT)
print("Original manifest modified: NO")
print("Original backgrounds modified: NO")
