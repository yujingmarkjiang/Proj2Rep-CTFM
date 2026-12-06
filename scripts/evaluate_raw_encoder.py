'How closely does the detector-measurement encoder reproduce the image encoder?'

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_raw_vs_image import FAR, NEAR, patients

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "raw_encoder_v1")
BODY = sys.argv[2] if len(sys.argv) > 2 else "C"  
SEED = 20261120
REPS = 2000
SOURCES = ["image_full", "raw_full", "raw_low", "image_low"]


def load():
    _, lesions = patients()
    frame = pd.concat([patients(body=b)[0] for b in BODY], ignore_index=True)
    parts = [dict(np.load(f)) for f in sorted(OUT.glob("fold*.npz"))]
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d = pd.DataFrame({"patient": a["patient"], "z0": a["z0"], "u": a["fraction"]}).merge(frame, on="patient", how="left")
    y = []
    for r in d.itertuples():
        lz = lesions.z_mm[lesions.patient == r.patient].to_numpy()
        gap = np.abs(lz - r.z0).min() if len(lz) else np.inf
        y.append(1.0 if gap <= NEAR else 0.0 if gap > FAR else np.nan)
    d["nodule_slab"] = y
    return d, a, len(parts)


def r2(pred, target, centre):
    return float(np.mean(1 - ((pred - target) ** 2).sum(0) / ((target - centre) ** 2).sum(0)))


def cosine(pred, target, centre):
    p, t = pred - centre, target - centre
    return float(np.median((p * t).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1))))


def retrieval(query, bank, patient):
    """Nearest image embedding to each query: same slab, and same patient."""
    d = (query**2).sum(1)[:, None] - 2 * query @ bank.T + (bank**2).sum(1)[None]
    best = d.argmin(1)
    return float((best == np.arange(len(query))).mean()), float((patient[best] == patient).mean())


def position_embedding(d, target):
    """Cross-fitted embedding predicted from slab position and scanner vendor only."""
    x = np.column_stack([d.u, d.u**2, d.u**3, d.siemens, d.siemens * d.u])
    out = np.zeros_like(target)
    for f in sorted(d.fold.unique()):
        tr, te = (d.fold != f).to_numpy(), (d.fold == f).to_numpy()
        out[te] = Ridge(1e-3).fit(x[tr], target[tr]).predict(x[te])
    return out


def agreement(d, a):
    t = a["image_full"]
    mu, sd = t.mean(0), t.std(0)
    z = lambda v: (v - mu) / sd  # noqa: E731
    cand = {"raw_full": a["raw_full"], "raw_low": a["raw_low"], "position_only": position_embedding(d, t)}
    has_low = ~np.isnan(a["image_low"][:, 0])
    ids = d.patient.to_numpy()
    rows = {p: np.flatnonzero(ids == p) for p in np.unique(ids)}

    def stats(idx):
        c = t[idx].mean(0)
        out = {}
        for k, v in cand.items():
            out[f"r2_{k}"] = r2(v[idx], t[idx], c)
            out[f"cosine_{k}"] = cosine(z(v[idx]), z(t[idx]), 0 * c)
        j = idx[has_low[idx]]
        if len(j):
            c = t[j].mean(0)
            for k, v in {"raw_full": a["raw_full"], "raw_low": a["raw_low"], "image_low": a["image_low"]}.items():
                out[f"lowsubset_r2_{k}"] = r2(v[j], t[j], c)
            out["lowsubset_r2_raw_low_minus_image_low"] = out["lowsubset_r2_raw_low"] - out["lowsubset_r2_image_low"]
        return out

    point = stats(np.arange(len(d)))
    rng = np.random.default_rng(SEED)
    boot = pd.DataFrame([stats(np.concatenate([rows[p] for p in rng.choice(list(rows), len(rows))])) for _ in range(500)])
    est = {k: {"estimate": v, "low": float(boot[k].quantile(0.025)), "high": float(boot[k].quantile(0.975))} for k, v in point.items()}
    tr, rr = a["image_full_regions"].astype(np.float32).reshape(-1, t.shape[1]), a["raw_full_regions"].astype(np.float32).reshape(-1, t.shape[1])
    rl = a["raw_low_regions"].astype(np.float32).reshape(-1, t.shape[1])
    extra = {"regions_r2_raw_full": r2(rr, tr, tr.mean(0)), "regions_r2_raw_low": r2(rl, tr, tr.mean(0))}
    for k in ("raw_full", "raw_low", "position_only"):
        s, p = retrieval(z(cand[k]), z(t), ids)
        extra[f"retrieval_same_slab_{k}"], extra[f"retrieval_same_patient_{k}"] = s, p
    j = np.flatnonzero(has_low)
    for k in ("image_low", "raw_low"):
        s, p = retrieval(z(a[k][j]), z(t[j]), ids[j])
        extra[f"lowsubset_retrieval_same_slab_{k}"], extra[f"lowsubset_retrieval_same_patient_{k}"] = s, p
    return {"slabs": len(d), "patients": len(rows), "slabs_with_low_dose_images": int(has_low.sum()),
            "patients_with_low_dose_images": int(d.patient[has_low].nunique()), "estimates": est, **extra}  # fmt: skip


def probe(x, y, groups):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    grid = {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1]}
    return GridSearchCV(model, grid, cv=GroupKFold(4), scoring="roc_auc").fit(x, y, groups=groups).best_estimator_


def downstream(d, a, task):
    """Cross-fitted probe scores for every (training source, test source)."""
    if task == "sex":  
        g = d.groupby("patient", sort=False)
        meta = g[["fold", "female"]].first().reset_index().rename(columns={"female": "y"})
        index = [np.flatnonzero(d.patient.to_numpy() == p) for p in meta.patient]
        feats = {s: np.stack([a[s][i].mean(0) for i in index]) for s in SOURCES}
    else:
        meta = d[["patient", "fold"]].assign(y=d.nodule_slab)
        feats = {s: a[s] for s in SOURCES}
    y, fold, pid = meta.y.to_numpy(), meta.fold.to_numpy(), meta.patient.to_numpy()
    ok = ~np.isnan(y)
    trains = {"image": ["image_full"], "raw": ["raw_full"], "both": ["image_full", "raw_full"]}
    scores = meta[["patient", "y"]].copy()
    for name, parts in trains.items():
        for s in SOURCES:
            scores[f"{name}>{s}"] = np.nan
        for f in np.unique(fold):
            tr = np.flatnonzero((fold != f) & ok)
            m = probe(np.concatenate([feats[p][tr] for p in parts]), np.tile(y[tr], len(parts)), np.tile(pid[tr], len(parts)))
            te = np.flatnonzero(fold == f)
            for s in SOURCES:
                v = ~np.isnan(feats[s][te, 0])
                scores.loc[te[v], f"{name}>{s}"] = m.decision_function(feats[s][te[v]])
    if task == "nodule":
        x = np.column_stack([d.u, d.u**2, d.u**3, d.siemens, d.siemens * d.u])
        scores["position"] = np.nan
        for f in np.unique(fold):
            tr, te = (fold != f) & ok, fold == f
            scores.loc[te, "position"] = LogisticRegression(C=10, max_iter=2000).fit(x[tr], y[tr]).decision_function(x[te])
    return scores


def auc(y, s):
    k = ~(np.isnan(y) | np.isnan(s))
    return roc_auc_score(y[k], s[k]) if len(np.unique(y[k])) == 2 else np.nan


def summarize(scores):
    cols = [c for c in scores.columns if c not in ("patient", "y")]
    y = scores.y.to_numpy()
    ids = scores.patient.to_numpy()
    rows = {p: np.flatnonzero(ids == p) for p in np.unique(ids)}
    low = scores.patient[scores["image>image_low"].notna()].unique()

    def stats(idx, lowidx):
        out = {c: auc(y[idx], scores[c].to_numpy()[idx]) for c in cols}
        for t in ("image", "raw", "both"):
            out[f"{t}: raw_full - image_full"] = out[f"{t}>raw_full"] - out[f"{t}>image_full"]
            
            r, i = (auc(y[lowidx], scores[f"{t}>{s}"].to_numpy()[lowidx]) for s in ("raw_low", "image_low"))
            out[f"{t}>raw_low (low subset)"] = r
            out[f"{t}: raw_low - image_low (low subset)"] = r - i
        out["image_full: both-trained - image-trained"] = out["both>image_full"] - out["image>image_full"]
        out["raw_full: both-trained - raw-trained"] = out["both>raw_full"] - out["raw>raw_full"]
        return out

    pick = lambda ps: np.concatenate([rows[p] for p in ps])  # noqa: E731
    point = stats(np.arange(len(y)), pick(low))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(REPS):
        ps = rng.choice(list(rows), len(rows))
        boot.append(stats(pick(ps), pick([p for p in ps if p in set(low)])))
    boot = pd.DataFrame(boot)
    k = ~np.isnan(y)
    return {"rows_scored": int(k.sum()), "positives": int(y[k].sum()), "patients": len(rows), "patients_low_subset": len(low),
            "estimates": {c: {"estimate": float(v), "low": float(np.nanpercentile(boot[c], 2.5)),
                              "high": float(np.nanpercentile(boot[c], 97.5))} for c, v in point.items()}}  # fmt: skip


if __name__ == "__main__":
    d, a, folds = load()
    result = {"folds_present": folds, "agreement": agreement(d, a)}
    print("folds", folds)
    for k, v in result["agreement"].items():
        if k != "estimates":
            print(f"   {k:44s} {v}")
    for k, v in result["agreement"]["estimates"].items():
        print(f"   {k:44s} {v['estimate']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]")
    for task in ("sex", "nodule"):
        if task == "nodule" and not (d.nodule_slab == 1).any():  
            continue
        s = downstream(d, a, task)
        s.to_csv(OUT / f"probe_scores_{task}.csv", index=False)
        result[task] = summarize(s)
        print(task, {k: v for k, v in result[task].items() if k != "estimates"})
        for k, v in result[task]["estimates"].items():
            print(f"   {k:44s} {v['estimate']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]")
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
