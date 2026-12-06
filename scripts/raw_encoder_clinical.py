"Clinical tasks from the collection's radiologist reference, read from raw and image embeddings."

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_raw_vs_image import FAR, NEAR, PAIR, ROOT, patients  # noqa: E402

OUT = ROOT / "results" / sys.argv[1]
SOURCES = ["image_full", "raw_full", "raw_low", "image_low"]
SEED, REPS = 20261121, 1000


def probe(x, y, groups):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    grid = {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1]}
    return GridSearchCV(model, grid, cv=GroupKFold(4), scoring="roc_auc").fit(x, y, groups=groups).best_estimator_


def near(d, lesions):
    """1 if a lesion lies inside the slab, 0 if none is close, NaN in between."""
    y = []
    for r in d.itertuples():
        lz = lesions.z_mm[lesions.patient == r.patient].to_numpy()
        gap = np.abs(lz - r.z0).min() if len(lz) else np.inf
        y.append(1.0 if gap <= NEAR else 0.0 if gap > FAR else np.nan)
    return np.array(y)


def auc(y, s):
    k = ~(np.isnan(y) | np.isnan(s))
    return roc_auc_score(y[k], s[k]) if len(np.unique(y[k])) == 2 else np.nan


def run(name, meta, feats, position=None):
    """meta: patient, fold, y. feats: source -> array. Returns estimates with patient-bootstrap intervals."""
    y, fold, pid = meta.y.to_numpy(float), meta.fold.to_numpy(), meta.patient.to_numpy()
    ok = ~np.isnan(y)
    s = {k: np.full(len(y), np.nan) for k in SOURCES}
    if position is not None:
        s["position_only"] = np.full(len(y), np.nan)
    for f in np.unique(fold):
        tr, te = np.flatnonzero((fold != f) & ok), np.flatnonzero(fold == f)
        m = probe(feats["image_full"][tr], y[tr], pid[tr])
        for k in SOURCES:
            v = ~np.isnan(feats[k][te, 0])
            s[k][te[v]] = m.decision_function(feats[k][te[v]])
        if position is not None:
            s["position_only"][te] = LogisticRegression(C=10, max_iter=2000).fit(position[tr], y[tr]).decision_function(position[te])
    rows = {p: np.flatnonzero(pid == p) for p in np.unique(pid)}
    low = set(pid[~np.isnan(s["image_low"])])

    def stats(ps):
        i = np.concatenate([rows[p] for p in ps])
        j = np.concatenate([rows[p] for p in ps if p in low]) if any(p in low for p in ps) else i[:0]
        o = {k: auc(y[i], v[i]) for k, v in s.items() if k != "image_low"}
        o["raw_full - image_full"] = o["raw_full"] - o["image_full"]
        o["raw_low - image_full"] = o["raw_low"] - o["image_full"]
        if len(j):
            o["low subset: image_full"], o["low subset: raw_low"] = auc(y[j], s["image_full"][j]), auc(y[j], s["raw_low"][j])
            o["low subset: scanner low-dose image"] = auc(y[j], s["image_low"][j])
            o["low subset: raw_low - scanner low-dose image"] = o["low subset: raw_low"] - o["low subset: scanner low-dose image"]
        return o

    point = stats(list(rows))
    rng = np.random.default_rng(SEED)
    boot = pd.DataFrame([stats(rng.choice(list(rows), len(rows))) for _ in range(REPS)])
    est = {k: {"estimate": float(v), "low": float(np.nanpercentile(boot[k], 2.5)), "high": float(np.nanpercentile(boot[k], 97.5))} for k, v in point.items()}
    print(f"{name}: rows {int(ok.sum())}, positives {int(np.nansum(y))}, patients {len(rows)}, with low-dose images {len(low)}")
    for k, v in est.items():
        print(f"   {k:46s} {v['estimate']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]")
    return {"rows": int(ok.sum()), "positives": int(np.nansum(y)), "patients": len(rows), "patients_low_subset": len(low), "estimates": est}


if __name__ == "__main__":
    parts = [dict(np.load(f)) for f in sorted(OUT.glob("fold*.npz"))]
    a = {k: np.concatenate([p[k] for p in parts]) for k in ["patient", "z0", "fraction", *SOURCES]}
    frame = pd.concat([patients(body=b)[0] for b in "CL"], ignore_index=True)
    d = pd.DataFrame({"patient": a["patient"], "z0": a["z0"], "u": a["fraction"]}).merge(frame, on="patient", how="left")
    chest, liver = pd.read_csv(PAIR / "lesions.csv"), pd.read_csv(PAIR / "lesions_abdomen.csv")
    pos = np.column_stack([d.u, d.u**2, d.u**3, d.siemens, d.siemens * d.u])
    result = {}
    for name, letter, lesions in (("chest: nodule in slab", "C", chest), ("abdomen: liver lesion in slab", "L", liver),
                                  ("abdomen: liver metastasis in slab", "L", liver[liver.malignant == 1])):  # fmt: skip
        m = (d.patient.str[0] == letter).to_numpy()
        if not m.any():
            continue
        meta = d[m][["patient", "fold"]].assign(y=near(d[m], lesions)).reset_index(drop=True)
        result[name] = run(name, meta, {k: a[k][m] for k in SOURCES}, pos[m])
    ab = d[d.patient.str[0] == "L"]
    if len(ab):
        g = ab.groupby("patient", sort=False)
        meta = g[["fold"]].first().reset_index()
        meta["y"] = meta.patient.isin(liver.patient[liver.malignant == 1]).astype(float)
        index = [np.flatnonzero(d.patient.to_numpy() == p) for p in meta.patient]
        feats = {k: np.stack([a[k][i].mean(0) for i in index]) for k in SOURCES}
        result["abdomen: patient has a liver metastasis"] = run("abdomen: patient has a liver metastasis", meta, feats)
    (OUT / "clinical.json").write_text(json.dumps(result, indent=2) + "\n")
