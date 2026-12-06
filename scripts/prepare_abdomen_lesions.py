"Liver lesions of the abdomen scans, from the collection's reference table."

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_raw_vs_image import FULL, PAIR, ROOT  # noqa: E402

TABLE = next((ROOT / "data/raw/public/ctpd_full/clinical").glob("*/abdomen/Abdomen*.xlsx"))
DIAGNOSIS = {200: "metastasis", 201: "cyst", 202: "hemangioma", 203: "focal fat", 212: "ablation defect"}
PROOF = {204: "surgical excision", 205: "surgical biopsy", 206: "image-guided biopsy"}

d = pd.read_excel(TABLE, sheet_name="Abdomen", header=1)
d.columns = [str(c).strip() for c in d.columns]
rows, skipped = [], []
for _, r in d.iterrows():
    meta = FULL / r.Case / "full_dose_images.json"
    p = str(r["Location_(Pixel Coordinates)"]).split()  
    if not meta.exists() or len(p) < 6:
        skipped.append(r.Case)
        continue
    m = json.loads(meta.read_text())
    inst = int(float(p[5]))
    if m["series"] != r.SeriesUID or inst not in m["instance"]:
        skipped.append(r.Case)
        continue
    rows.append({"patient": r.Case, "lesion": int(r["Lesion ID"]), "column": float(p[3]), "row": float(p[4]), "instance": inst,
                 "z_mm": m["z_mm"][m["instance"].index(inst)], "radius_mm": float(p[1]) * m["pixel_spacing_mm"][0],
                 "segment": int(r.Anatomic_Location) - 101, "diagnosis": DIAGNOSIS[int(r.Diagnosis)],
                 "malignant": int(r.Diagnosis == 200), "proof": PROOF.get(r.Resection_or_Biopsy, "imaging and follow-up")})  # fmt: skip
out = pd.DataFrame(rows)
out.to_csv(PAIR / "lesions_abdomen.csv", index=False)
print(len(out), "lesions in", out.patient.nunique(), "patients; skipped rows:", len(skipped), sorted(set(skipped)))
print(out.diagnosis.value_counts().to_dict(), out.proof.value_counts().to_dict())
print("patients with a metastasis:", out[out.malignant == 1].patient.nunique(), "| radius mm quartiles", out.radius_mm.quantile([0.25, 0.5, 0.75]).round(1).tolist())
