'Secondary endpoints for the waveform-increment question.'

import json

import evaluate_spiro_mortality as ev
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SETS = ["demographic", "conventional", "conventional+shape", "conventional+random_encoder", "conventional+encoder"]
DIAGNOSES = ["emphysema", "chronic_bronchitis", "asthma"]
REPS = 1000


def interval(values, point):
    lo, hi = np.percentile(values, [2.5, 97.5])
    values = np.asarray(values)
    return {"estimate": float(point), "low": float(lo), "high": float(hi),
            "p_two_sided": float(min(1, 2 * min((values <= 0).mean(), (values >= 0).mean())))}  # fmt: skip


def respiratory_death(d, parts, old):
    """Cause-specific model trained and evaluated without a horizon cap."""
    ev.HORIZON = 10**6
    c = d.copy()
    c["died"] = ((d.died == 1) & (d.cause == "chronic_lower_respiratory")).astype(int)
    y = c.died[old].to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=ev.SEED).split(y, y))
    fits = dict(Parallel(len(SETS))(delayed(ev.fit_set)(n, parts, c, old, folds) for n in SETS))
    new, hist = c[~old].reset_index(drop=True), c[old].reset_index(drop=True)
    out = {"events_development": int(y.sum()), "events_external": int(new.died.sum())}
    for scope, frame, scores in [
        ("external", new, {k: v["score"][~old] for k, v in fits.items()}),
        ("internal_crossfit", hist, {k: v["internal"] for k, v in fits.items()}),
    ]:
        m, e = frame.months.to_numpy(), frame.died.to_numpy()
        point = {k: ev.cindex(m, e, s) for k, s in scores.items()}

        def one(seed, m=m, e=e, scores=scores):
            idx = np.random.default_rng(seed).integers(0, len(m), len(m))
            return {k: ev.cindex(m[idx], e[idx], s[idx]) for k, s in scores.items()}

        b = pd.DataFrame(Parallel(64)(delayed(one)(ev.SEED + i) for i in range(REPS)))
        out[scope] = {k: {"estimate": point[k], "low": float(np.percentile(b[k], 2.5)), "high": float(np.percentile(b[k], 97.5))} for k in SETS}
        out[scope]["differences_vs_conventional"] = {
            k: interval(b[k] - b["conventional"], point[k] - point["conventional"]) for k in SETS if k != "conventional"
        }
    return out


def diagnosis(name, d, parts, old):
    keep = d[name].notna().to_numpy()
    y = d[name].fillna(0).to_numpy().astype(int)
    tr, te = old & keep, ~old & keep
    prob = {}
    for s in SETS:
        x = ev.design(parts, ev.SETS[s], np.flatnonzero(tr))
        model = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5, scoring="neg_log_loss", max_iter=3000).fit(x[tr], y[tr])
        prob[s] = model.predict_proba(x[te])[:, 1]
    yt = y[te]
    point = {k: roc_auc_score(yt, p) for k, p in prob.items()}
    rng = np.random.default_rng(ev.SEED)
    rows = []
    for _ in range(REPS):
        idx = rng.integers(0, len(yt), len(yt))
        rows.append({k: roc_auc_score(yt[idx], p[idx]) for k, p in prob.items()})
    b = pd.DataFrame(rows)
    return name, {
        "cases_development": int(y[tr].sum()), "n_development": int(tr.sum()),
        "cases_external": int(yt.sum()), "n_external": int(te.sum()),
        "external_auroc": {k: {"estimate": point[k], "low": float(np.percentile(b[k], 2.5)), "high": float(np.percentile(b[k], 97.5))} for k in SETS},
        "differences_vs_conventional": {
            k: interval(b[k] - b["conventional"], point[k] - point["conventional"]) for k in SETS if k != "conventional"
        },
    }  # fmt: skip


def main():
    d, wave = ev.load()
    parts = ev.blocks(d, wave)
    old = (d.cohort == "nhanes3").to_numpy()
    result = {"prevalent_diagnosis": dict(Parallel(len(DIAGNOSES))(delayed(diagnosis)(n, d, parts, old) for n in DIAGNOSES))}
    result["respiratory_death"] = respiratory_death(d, parts, old)
    (ev.OUT / "secondary.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    for n, r in result["prevalent_diagnosis"].items():
        print(n, r["cases_external"], {k: round(v["estimate"], 4) for k, v in r["external_auroc"].items()})
        for k, v in r["differences_vs_conventional"].items():
            print(f"   {k:32s} {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}] p={v['p_two_sided']:.3f}")
    r = result["respiratory_death"]
    print("respiratory death", r["events_development"], r["events_external"])
    for scope in ("external", "internal_crossfit"):
        print(scope, {k: round(r[scope][k]["estimate"], 4) for k in SETS})
        for k, v in r[scope]["differences_vs_conventional"].items():
            print(f"   {k:32s} {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}] p={v['p_two_sided']:.3f}")


if __name__ == "__main__":
    main()
