'Compare the projection and image arms on identical held-out slabs.'

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from train_raw_vs_image import patients

ROOT = Path(__file__).resolve().parents[1]
LOW = len(sys.argv) > 1 and sys.argv[1] == "low"  
OUT = ROOT / ("results/raw_vs_image_lowtrain_v1" if LOW else "results/raw_vs_image_v1")
ARMS = ["projection", "image"]
SCORED = [*ARMS, "position"]
REPS = 2000
SEED = 20261119


def scores(target, arm, dose):
    """Seed-averaged out-of-fold scores, restricted to folds present in every seed."""
    frames = {}
    for f in sorted((OUT / target / arm).glob(f"seed*_fold*_{dose}.csv")):
        frames.setdefault(f.name.split("_")[0], []).append(pd.read_csv(f))
    if not frames:
        return None, 0
    per_seed = [pd.concat(v).set_index(["patient", "z0"]) for v in frames.values()]
    keep = per_seed[0].index
    for s in per_seed[1:]:
        keep = keep.intersection(s.index)
    d = per_seed[0].loc[keep, ["y"]].copy()
    d["score"] = np.mean([s.loc[keep, "score"].to_numpy() for s in per_seed], 0)
    single = [auc_slab(s.loc[keep].reset_index()) for s in per_seed]
    return d.reset_index(), single


def auc_slab(d):
    k = d.y.notna()
    return roc_auc_score(d.y[k], d.score[k]) if d.y[k].nunique() == 2 else np.nan


def auc_patient(d, target):
    g = d.groupby("patient")
    y = g.y.max().fillna(0) if target == "nodule" else g.y.first()
    s = g.score.max() if target == "nodule" else g.score.mean()
    return roc_auc_score(y, s) if y.nunique() == 2 else np.nan


def position(m):
    """Cross-fitted score from slab position along the scan and scanner vendor only."""
    frame, _ = patients(LOW)
    d = m.merge(frame[["patient", "fold", "siemens"]], on="patient")
    span = d.groupby("patient").z0.transform
    u = (d.z0 - span("min")) / (span("max") - span("min"))
    x = np.column_stack([u, u**2, u**3, d.siemens, d.siemens * u])
    out = np.zeros(len(d))
    for f in sorted(d.fold.unique()):
        tr = (d.fold != f).to_numpy() & d.y.notna().to_numpy()
        te = (d.fold == f).to_numpy()
        out[te] = LogisticRegression(C=10, max_iter=2000).fit(x[tr], d.y[tr]).decision_function(x[te])
    return pd.Series(out, index=d.set_index(["patient", "z0"]).index)


def summarize(target, dose):
    data = {}
    single = {}
    for arm in ARMS:
        data[arm], single[arm] = scores(target, arm, dose)
    if any(v is None for v in data.values()):
        return None
    m = data["projection"].merge(data["image"], on=["patient", "z0", "y"], suffixes=("_projection", "_image"))
    m["score_position"] = position(m).reindex(pd.MultiIndex.from_frame(m[["patient", "z0"]])).to_numpy()
    ids = m.patient.unique()
    groups = {p: g for p, g in m.groupby("patient")}

    def stats(frame):
        out = {}
        for arm in SCORED:
            d = frame.rename(columns={f"score_{arm}": "score"})
            out[f"slab_{arm}"] = auc_slab(d)
            out[f"patient_{arm}"] = auc_patient(d, target)
        for level in ("slab", "patient"):
            out[f"{level}_difference"] = out[f"{level}_projection"] - out[f"{level}_image"]
            for arm in ARMS:
                out[f"{level}_{arm}_minus_position"] = out[f"{level}_{arm}"] - out[f"{level}_position"]
        return out

    point = stats(m)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(REPS):
        pick = rng.choice(ids, len(ids))
        boot.append(stats(pd.concat([groups[p].assign(patient=f"{p}_{i}") for i, p in enumerate(pick)])))
    boot = pd.DataFrame(boot)
    k = m.y.notna()
    return {
        "patients": len(ids), "slabs_scored": int(k.sum()), "positive_slabs": int(m.y[k].sum()),
        "positive_patients": int(m.groupby("patient").y.max().fillna(0).sum()),
        "seeds": {a: len(single[a]) for a in ARMS},
        "single_seed_slab_auroc": {a: [float(x) for x in single[a]] for a in ARMS},
        "estimates": {c: {"estimate": float(point[c]), "low": float(np.nanpercentile(boot[c], 2.5)),
                          "high": float(np.nanpercentile(boot[c], 97.5))} for c in point},
    }  # fmt: skip


if __name__ == "__main__":
    result = {}
    for target in ("nodule", "sex"):
        for dose in ("full", "low"):
            r = summarize(target, dose)
            if r is None:
                continue
            result[f"{target}_{dose}"] = r
            print(target, dose, {k: r[k] for k in ("patients", "slabs_scored", "positive_slabs", "seeds")})
            for c, v in r["estimates"].items():
                print(f"   {c:34s} {v['estimate']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]")
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
