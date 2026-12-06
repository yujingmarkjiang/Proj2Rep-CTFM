'Lesion-level tasks on the 4 x 4 regional embeddings, image-trained probes applied unchanged to raw embeddings.'

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT / "data/processed/ctpd_pairs_v1"
NEAR, FAR = 12.0, 24.0
SOURCES = ["image_full", "raw_full", "raw_low", "image_low"]
REPS, SEED = 300, 20261125


def lesions(grid=4):
    """Lesion table with the region cell of each lesion centre on a grid x grid split of the 512 x 512 image."""
    c = pd.read_csv(PAIR / "lesions.csv").assign(region="C", malignant=np.nan)
    a = pd.read_csv(PAIR / "lesions_abdomen.csv").assign(region="L")
    t = pd.concat([c, a], ignore_index=True)
    size = 512 // grid
    t["cell"] = (t.row // size).clip(0, grid - 1).astype(int) * grid + (t.column // size).clip(0, grid - 1).astype(int)
    return t


def grid_of(model):
    with np.load(ROOT / "results" / model / "fold0.npz", allow_pickle=True) as d:
        return int(round(np.sqrt(d["image_full_regions"].shape[1])))


def rows(model, les):
    """One row per (slab, region): fold, patient, labels, and the regional embeddings of every source."""
    by = {p: (g.z_mm.to_numpy(), g.cell.to_numpy(), g.malignant.to_numpy(dtype=float)) for p, g in les.groupby("patient")}
    none = (np.zeros(0), np.zeros(0, int), np.zeros(0))
    frames, feats = [], {s: [] for s in SOURCES}
    for f in range(5):
        path = ROOT / "results" / model / f"fold{f}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        P, Z, frac = d["patient"].astype(str), d["z0"].astype(float), d["fraction"].astype(float)
        keep = np.flatnonzero(P != "L035")
        cells = d["image_full_regions"].shape[1]
        lesion = np.zeros((len(keep), cells))
        metast = np.full((len(keep), cells), np.nan)
        for j, i in enumerate(keep):
            z, cell, mal = by.get(P[i], none)
            gap = np.abs(z - Z[i])
            for c in np.unique(cell):
                g, m = gap[cell == c], mal[cell == c]
                if (g <= NEAR).any():
                    lesion[j, c] = 1
                    if P[i][0] == "L":
                        metast[j, c] = np.nanmax(m[g <= NEAR])
                elif (g <= FAR).any():
                    lesion[j, c] = np.nan
        n = len(keep)
        frames.append(pd.DataFrame({"fold": f, "patient": np.repeat(P[keep], cells), "region": np.repeat([p[0] for p in P[keep]], cells),
                                    "cell": np.tile(np.arange(cells), n), "fraction": np.repeat(frac[keep], cells),
                                    "lesion": lesion.ravel(), "metastasis": metast.ravel()}))  # fmt: skip
        for s in SOURCES:
            feats[s].append(d[f"{s}_regions"][keep].astype(np.float32).reshape(-1, d[f"{s}_regions"].shape[-1]))
    if not frames:
        return pd.DataFrame(), {}
    return pd.concat(frames, ignore_index=True), {s: np.concatenate(v) for s, v in feats.items()}


def oof(frame, feats, task, mask):
    """Out-of-fold scores for every source, plus the anatomy-only baseline."""
    y = frame[task].to_numpy()
    scores = {s: np.full(len(frame), np.nan) for s in [*SOURCES, "anatomy"]}
    anat = np.c_[OneHotEncoder(sparse_output=False).fit_transform(frame[["cell"]]), frame.fraction.to_numpy()]
    for f in sorted(frame.fold.unique()):
        tr = mask & (frame.fold != f).to_numpy() & ~np.isnan(y)
        te = mask & (frame.fold == f).to_numpy() & ~np.isnan(y)
        if tr.sum() < 20 or len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
        m.fit(feats["image_full"][tr], y[tr])
        for s in SOURCES:
            ok = te & ~np.isnan(feats[s][:, 0])
            scores[s][ok] = m.predict_proba(feats[s][ok])[:, 1]
        b = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(anat[tr], y[tr])
        scores["anatomy"][te] = b.predict_proba(anat[te])[:, 1]
    return y, scores


def auc_ci(frame, y, scores, keys, mask):
    rng = np.random.default_rng(SEED)
    pats = frame.patient.to_numpy()
    res = {}
    for k in keys:
        a = scores[k[0]] if isinstance(k, tuple) else scores[k]
        b = scores[k[1]] if isinstance(k, tuple) else None
        ok = mask & ~np.isnan(y) & ~np.isnan(a) & (np.ones_like(a, bool) if b is None else ~np.isnan(b))
        if ok.sum() == 0 or len(np.unique(y[ok])) < 2:
            continue
        ids = np.unique(pats[ok])
        idx = {p: np.flatnonzero(ok & (pats == p)) for p in ids}

        def stat(sel):
            yy = y[sel]
            if len(np.unique(yy)) < 2:
                return np.nan
            return roc_auc_score(yy, a[sel]) - (roc_auc_score(yy, b[sel]) if b is not None else 0)

        est = stat(np.flatnonzero(ok))
        boot = [stat(np.concatenate([idx[p] for p in rng.choice(ids, len(ids))])) for _ in range(REPS)]
        lo, hi = np.nanquantile(boot, [0.025, 0.975])
        name = k if isinstance(k, str) else f"{k[0]} - {k[1]}"
        res[name] = {"auroc": round(float(est), 4), "low": round(float(lo), 4), "high": round(float(hi), 4),
                     "patients": int(len(ids)), "positives": int(np.nansum(y[ok]))}  # fmt: skip
    return res


def main(models):
    for model in models:
        grid = grid_of(model)
        frame, feats = rows(model, lesions(grid))
        if frame.empty:
            print(model, "no results")
            continue
        report = {}
        tasks = [("chest: nodule in region", "lesion", frame.region.eq("C").to_numpy()),
                 ("abdomen: liver lesion in region", "lesion", frame.region.eq("L").to_numpy()),
                 ("abdomen: metastasis vs benign lesion", "metastasis", frame.region.eq("L").to_numpy())]  # fmt: skip
        keys = [*SOURCES, "anatomy", ("raw_full", "image_full"), ("raw_low", "image_full"), ("raw_low", "image_low")]
        for name, task, mask in tasks:
            y, scores = oof(frame, feats, task, mask)
            report[name] = auc_ci(frame, y, scores, keys, mask)
        (ROOT / "results" / model / "lesion.json").write_text(json.dumps(report, indent=1) + "\n")
        print(f"\n{model} ({grid} x {grid} regions, out-of-fold, {frame.fold.nunique()} folds)")
        for name, r in report.items():
            print(f"  {name}")
            for k, v in r.items():
                print(f"    {k:26s} {v['auroc']:+.3f} ({v['low']:+.3f}, {v['high']:+.3f})  {v['patients']} pts, {v['positives']} pos")


if __name__ == "__main__":
    main(sys.argv[1:])
