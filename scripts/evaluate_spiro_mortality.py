'Does spirometry waveform shape predict death beyond conventional indices?'

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/processed/spiro_pretraining_v1"
DATA = ROOT / "data/processed/spiro_mortality_v1"
OUT = ROOT / "results/spiro_mortality_v1"
HORIZON = 144  
SEED = 20261119
COMPONENTS = 32
PENALTIES = (0.003, 0.01, 0.03, 0.1)
CONDITIONS = ["asthma", "chronic_bronchitis", "emphysema", "heart_failure",
              "heart_attack", "stroke", "cancer", "diabetes"]  # fmt: skip
SETS = {
    "demographic": ["demo"],
    "conventional": ["demo", "conv"],
    "conventional+shape": ["demo", "conv", "shape"],
    "conventional+random_encoder": ["demo", "conv", "random"],
    "conventional+encoder": ["demo", "conv", "learned"],
    "conventional+shape+encoder": ["demo", "conv", "shape", "learned"],
    "conventional+conditions": ["demo", "conv", "cond"],
    "conventional+conditions+encoder": ["demo", "conv", "cond", "learned"],
}
REFERENCE = {"conventional+conditions+encoder": "conventional+conditions"}


def load():
    d = pd.read_csv(DATA / "cohort.csv")
    d["bank"] = d.cohort.map({"nhanes3": "nhanes3", "2007-2008": "E", "2009-2010": "F", "2011-2012": "G"})
    wave = {}
    for kind in ("learned", "random"):
        parts = [
            pd.read_csv(BANK / f"{b}_{kind}.csv").assign(bank=b)
            for b in ("nhanes3", "E", "F", "G")
        ]
        wave[kind] = d[["bank", "seqn"]].merge(pd.concat(parts), on=["bank", "seqn"], how="left")
        if wave[kind].isna().any().any():
            raise ValueError("Cohort member without waveform features")
    return d, wave


def blocks(d, wave):
    age = (d.age_years - 50) / 10
    bmi = (d.bmi - 27) / 5
    cur, former = (d.smoking == "current") * 1.0, (d.smoking == "former") * 1.0
    demo = pd.DataFrame({
        "age": age, "age2": age**2, "female": d.female, "age_female": age * d.female,
        "log_height": np.log(d.height_cm), "bmi": bmi, "bmi2": bmi**2,
        "black": (d.race == "black") * 1.0, "mexican": (d.race == "mexican_american") * 1.0,
        "other_race": (d.race == "other") * 1.0,
        "current": cur, "former": former, "age_current": age * cur,
    })  # fmt: skip
    ratio = d.fev1_ml / d.fvc_ml
    conv = pd.DataFrame({
        "log_fev1": np.log(d.fev1_ml), "log_fvc": np.log(d.fvc_ml),
        "ratio": ratio, "ratio2": (ratio - 0.8) ** 2,
        "log_pef": np.log(d.pef_ml_s.clip(lower=100)),
        "log_fef": np.log(d.fef2575_ml_s.clip(lower=20)),
        "fev1_ht2": d.fev1_ml / 1000 / (d.height_cm / 100) ** 2,
    })  # fmt: skip
    conv["fev1_ht2_sq"] = (conv.fev1_ht2 - 1.0) ** 2
    conv["log_fev1_age"] = conv.log_fev1 * age
    cond = d[CONDITIONS].fillna(0.0)
    shape_cols = [c for c in wave["learned"] if not c.startswith("embedding") and c not in ("bank", "seqn")]
    emb_cols = [c for c in wave["learned"] if c.startswith("embedding")]
    return {
        "demo": demo, "conv": conv, "cond": cond,
        "shape": wave["learned"][shape_cols],
        "learned": wave["learned"][emb_cols], "random": wave["random"][emb_cols],
    }  # fmt: skip


def design(parts, names, train):
    """Standardize on training rows; reduce embeddings with training-row PCA."""
    cols = []
    for name in names:
        x = parts[name].to_numpy(float)
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
        z = np.clip((x - mu) / sd, -5, 5)
        if name in ("learned", "random"):
            pca = PCA(COMPONENTS, random_state=SEED).fit(z[train])
            z = pca.transform(z)
            z = z / z[train].std(0)
        cols.append(z)
    return np.hstack(cols)


def cox(x, months, died, penalty):
    frame = pd.DataFrame(x)
    frame["t"] = np.minimum(months, HORIZON)
    frame["e"] = died * (months <= HORIZON)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CoxPHFitter(penalizer=penalty).fit(frame, "t", "e")


def risk(model, x):
    return x @ model.params_.to_numpy()


def cindex(months, died, score, horizon=HORIZON):
    t = np.minimum(months, horizon)
    e = died * (months <= horizon)
    return concordance_index(t, -score, e)


def crossfit(parts, names, d, penalty, folds):
    out = np.zeros(len(d))
    for tr, te in folds:
        x = design({k: v.iloc[np.r_[tr, te]].reset_index(drop=True) for k, v in parts.items()}, names, np.arange(len(tr)))
        m = cox(x[: len(tr)], d.months.to_numpy()[tr], d.died.to_numpy()[tr], penalty)
        out[te] = risk(m, x[len(tr):])
    return out


def choose(parts, names, d, folds):
    scores = {
        p: cindex(d.months.to_numpy(), d.died.to_numpy(), crossfit(parts, names, d, p, folds))
        for p in PENALTIES
    }
    return max(scores, key=scores.get), scores


def fit_set(name, parts, d, old, folds):
    """Select the penalty by NHANES III CV, cross-fit there, refit and transfer."""
    names = SETS[name]
    old_parts = {k: v[old].reset_index(drop=True) for k, v in parts.items()}
    old_d = d[old].reset_index(drop=True)
    penalty, grid = choose(old_parts, names, old_d, folds)
    internal = crossfit(old_parts, names, old_d, penalty, folds)
    x = design(parts, names, np.flatnonzero(old))
    model = cox(x[old], old_d.months.to_numpy(), old_d.died.to_numpy(), penalty)
    score = risk(model, x)
    s5 = model.predict_survival_function(pd.DataFrame(x[~old]), times=[60]).to_numpy()[0]
    return name, {"penalty": penalty, "grid": grid, "internal": internal,
                  "score": score, "risk5": 1 - s5, "x": x}  # fmt: skip


def boot_one(seed, d, scores, pairs, horizon_binary, strata):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(g, len(g)) for g in strata])
    m, e, y = d.months.to_numpy()[idx], d.died.to_numpy()[idx], horizon_binary[idx]
    row = {}
    for k, s in scores.items():
        row[f"c|{k}"] = cindex(m, e, s[idx])
        row[f"auc|{k}"] = roc_auc_score(y, s[idx])
    for a, b in pairs:
        row[f"dc|{a}|{b}"] = row[f"c|{a}"] - row[f"c|{b}"]
        row[f"dauc|{a}|{b}"] = row[f"auc|{a}"] - row[f"auc|{b}"]
    return row


def summarize(d, scores, pairs, binary_months, reps, jobs):
    """Point estimates with cohort-stratified participant bootstrap intervals."""
    y = ((d.died == 1) & (d.months <= binary_months)).to_numpy().astype(int)
    strata = [np.flatnonzero(d.cohort.to_numpy() == c) for c in d.cohort.unique()]
    point = boot_point(d, scores, pairs, y)
    rows = Parallel(jobs)(
        delayed(boot_one)(SEED + i, d, scores, pairs, y, strata) for i in range(reps)
    )
    b = pd.DataFrame(rows)
    out = {}
    for k, v in point.items():
        lo, hi = np.percentile(b[k], [2.5, 97.5])
        out[k] = {"estimate": v, "low": lo, "high": hi}
        if k.startswith("d"):
            out[k]["p_two_sided"] = float(min(1, 2 * min((b[k] <= 0).mean(), (b[k] >= 0).mean())))
    return out


def boot_point(d, scores, pairs, y):
    m, e = d.months.to_numpy(), d.died.to_numpy()
    row = {}
    for k, s in scores.items():
        row[f"c|{k}"] = cindex(m, e, s)
        row[f"auc|{k}"] = roc_auc_score(y, s)
    for a, b in pairs:
        row[f"dc|{a}|{b}"] = row[f"c|{a}"] - row[f"c|{b}"]
        row[f"dauc|{a}|{b}"] = row[f"auc|{a}"] - row[f"auc|{b}"]
    return row


def cause_specific(d, scores, causes):
    """Cause-specific concordance: other deaths are censored at death."""
    out = {}
    for label, members in causes.items():
        e = ((d.died == 1) & d.cause.isin(members)).to_numpy().astype(int)
        out[label] = {"events": int((e * (d.months <= HORIZON)).sum())} | {
            k: cindex(d.months.to_numpy(), e, s) for k, s in scores.items()
        }
    return out


def calibration(y, p):
    order = np.argsort(p)
    groups = np.array_split(order, 10)
    return {
        "observed_over_expected": float(y.mean() / p.mean()),
        "brier": float(brier_score_loss(y, p)),
        "deciles": [{"predicted": float(p[g].mean()), "observed": float(y[g].mean()), "n": len(g)} for g in groups],
    }


def boosted(fits, d, old, months, names):
    """Nonlinear sensitivity: gradient boosting for death within `months`."""
    y = ((d.died == 1) & (d.months <= months)).to_numpy().astype(int)
    out = {}
    for n in names:
        x = fits[n]["x"]
        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.03, max_leaf_nodes=8, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=SEED,
        ).fit(x[old], y[old])  # fmt: skip
        out[n] = model.predict_proba(x[~old])[:, 1]
    return out, y[~old]


def main(reps, jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    d, wave = load()
    parts = blocks(d, wave)
    old = (d.cohort == "nhanes3").to_numpy()
    y_old = (d.died[old] * (d.months[old] <= HORIZON)).to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y_old, y_old))
    fits = dict(Parallel(min(jobs, len(SETS)))(delayed(fit_set)(n, parts, d, old, folds) for n in SETS))
    pairs = [(n, REFERENCE.get(n, "conventional")) for n in SETS if n not in ("conventional", "conventional+conditions")]
    new, hist = d[~old].reset_index(drop=True), d[old].reset_index(drop=True)
    ext = {k: v["score"][~old] for k, v in fits.items()}
    internal = {k: v["internal"] for k, v in fits.items()}
    respiratory = {"chronic_lower_respiratory": ["chronic_lower_respiratory"],
                   "heart": ["heart"], "cancer": ["cancer"]}  # fmt: skip
    result = {
        "design": {
            "development": "NHANES III 1988-1994", "external": "NHANES 2007-2012",
            "horizon_months": HORIZON, "embedding_components": COMPONENTS,
            "bootstrap_replicates": reps, "seed": SEED,
            "n_development": int(old.sum()), "n_external": int((~old).sum()),
            "deaths_development_within_horizon": int(y_old.sum()),
            "deaths_external": int(new.died.sum()),
            "external_deaths_within_5y": int(((new.died == 1) & (new.months <= 60)).sum()),
        },
        "penalties": {k: {"selected": v["penalty"], "cv_c": v["grid"]} for k, v in fits.items()},
        "external": summarize(new, ext, pairs, 60, reps, jobs),
        "external_by_cycle": {
            c: boot_point(new[new.cohort == c], {k: s[(new.cohort == c).to_numpy()] for k, s in ext.items()}, pairs,
                          ((new.died == 1) & (new.months <= 60)).to_numpy()[(new.cohort == c).to_numpy()].astype(int))
            for c in new.cohort.unique()
        },  # fmt: skip
        "internal_crossfit": summarize(hist, internal, pairs, 120, reps, jobs),
        "external_cause_specific": cause_specific(new, ext, respiratory),
        "internal_cause_specific": cause_specific(hist, internal, respiratory),
    }
    y5 = ((new.died == 1) & (new.months <= 60)).to_numpy().astype(int)
    result["external_5y_calibration"] = {
        k: calibration(y5, fits[k]["risk5"]) for k in ("conventional", "conventional+encoder")
    }
    gb, yb = boosted(fits, d, old, 60, ["conventional", "conventional+shape", "conventional+encoder"])
    result["external_boosted_5y"] = {
        k: {"auroc": float(roc_auc_score(yb, p)), "brier": float(brier_score_loss(yb, p))} for k, p in gb.items()
    }
    older = (new.age_years >= 40).to_numpy()
    result["external_age_40_to_79"] = boot_point(
        new[older], {k: s[older] for k, s in ext.items()}, pairs, y5[older]
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    pred = new[["cohort", "seqn", "months", "died", "cause"]].copy()
    for k, s in ext.items():
        pred[k] = s
    pred.to_csv(OUT / "external_predictions.csv", index=False)
    pred = hist[["cohort", "seqn", "months", "died", "cause"]].copy()
    for k, s in internal.items():
        pred[k] = s
    pred.to_csv(OUT / "internal_crossfit_predictions.csv", index=False)
    for scope in ("external", "internal_crossfit"):
        print(scope)
        for k, v in result[scope].items():
            print(f"  {k:60s} {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]" + (f" p={v['p_two_sided']:.3f}" if "p_two_sided" in v else ""))
    print(json.dumps({k: result[k] for k in ("external_cause_specific", "internal_cause_specific", "external_boosted_5y", "penalties")}, indent=1, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=64)
    a = p.parse_args()
    main(a.bootstrap, a.jobs)
