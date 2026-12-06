'Subgroup generalisation of the measurement route and of the image route trained identically (no GPU).'

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_classical_filters import boot_weights, r2_from, stats  # noqa: E402
from compare_fold0 import ROOT  # noqa: E402

A, B = "raw_encoder_v10_stress", "plain_encoder_v10_stress"
SUFFIX, ATOL = "", 1e-5  
CONDS = ["dose_1", "dose_0.1", "dose_0.025", "views_8"]
MIN_PATIENTS = 5


def covariates(ids):
    fold = {}
    for f in range(5):
        for p in np.unique(np.load(ROOT / "results" / A.removesuffix("_stress") / f"fold{f}.npz", allow_pickle=True)["patient"].astype(str)):
            fold[p] = f
    rows = []
    for p in ids:
        m = json.loads((ROOT / "data/processed/ctpd_full_v1" / p / "full_dose_projections.json").read_text())
        man = "Siemens" if m["manufacturer"].upper().startswith("SIEMENS") else "GE"
        region = "chest" if p[0] == "C" else "abdomen"
        rows.append({"patient": p, "region": region, "sex": {"F": "female", "M": "male"}[m["sex"]], "age": int(m["age"][:3]),
                     "manufacturer": man, "kvp": float(m["kvp"]), "pitch": float(m["pitch"]), "fold": fold[p],
                     "region_manufacturer": f"{region}, {man}"})  # fmt: skip
    d = pd.DataFrame(rows)
    t1, t2 = np.quantile(d.age, [1 / 3, 2 / 3])
    d["age_tertile"] = np.where(d.age <= t1, f"age ≤ {t1:.0f} y", np.where(d.age <= t2, f"age {t1:.0f}–{t2:.0f} y", f"age > {t2:.0f} y"))
    d["tube_potential"] = np.where(d.kvp <= 100, "80–100 kVp", "120 kVp")
    d["pitch_group"] = np.where(d.pitch < 0.7, "pitch < 0.7", np.where(d.pitch < 0.95, "pitch 0.7–0.95", "pitch > 0.95"))
    d["fold"] = "fold " + d.fold.astype(str)
    return d


def main():
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(str(ROOT / "results" / B / "patients" / "*.npz")))
    ids = [p for p in ids if p != "L035" and (ROOT / "results" / A / "patients" / f"{p}.npz").exists()]
    cov = covariates(ids)
    cov.to_csv(ROOT / "results" / f"subgroup_covariates{SUFFIX}.csv", index=False)
    S = {}
    for p in ids:
        a, b = np.load(ROOT / "results" / A / "patients" / f"{p}.npz"), np.load(ROOT / "results" / B / "patients" / f"{p}.npz")
        assert np.allclose(a["z0"], b["z0"]) and np.allclose(a["image_full"], b["image_full"], atol=ATOL), p
        for c in CONDS:
            S[p, c] = (stats(a["raw_" + c], a["image_full"]), stats(b["raw_" + c], a["image_full"]))
    rng = np.random.default_rng(20261126)
    rows = []
    variables = ["all", "sex", "age_tertile", "manufacturer", "tube_potential", "pitch_group", "region_manufacturer", "fold"]
    for scope in ("chest", "abdomen", "all"):
        ds = cov if scope == "all" else cov[cov.region == scope]
        for var in variables:
            if var == "region_manufacturer" and scope != "all":
                continue
            levels = ["all"] if var == "all" else sorted(ds[var].unique())
            for lev in levels:
                who = ds.patient.tolist() if var == "all" else ds.patient[ds[var] == lev].tolist()
                if len(who) < MIN_PATIENTS:
                    continue
                W, one = boot_weights(len(who), rng), np.ones((1, len(who)))
                for c in CONDS:
                    sa, sb = [S[p, c][0] for p in who], [S[p, c][1] for p in who]
                    ea, eb, ba, bb = r2_from(sa, one)[0], r2_from(sb, one)[0], r2_from(sa, W), r2_from(sb, W)
                    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))  # noqa: E731
                    rows.append({"scope": scope, "variable": var, "level": lev, "patients": len(who), "slabs": int(sum(s[3] for s in sa)),
                                 "condition": c, "r2_measurement": ea, "measurement_low": q(ba)[0], "measurement_high": q(ba)[1],
                                 "r2_image": eb, "image_low": q(bb)[0], "image_high": q(bb)[1], "difference": ea - eb,
                                 "difference_low": q(ba - bb)[0], "difference_high": q(ba - bb)[1]})  # fmt: skip
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / f"subgroup_generalisation{SUFFIX}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert len(sys.argv) == 4 and sys.argv[3], "usage: subgroup_generalisation.py MEASUREMENT_MODEL IMAGE_MODEL SUFFIX"
        A, B, SUFFIX, ATOL = f"{sys.argv[1]}_stress", f"{sys.argv[2]}_stress", sys.argv[3], 0.1
    main()
