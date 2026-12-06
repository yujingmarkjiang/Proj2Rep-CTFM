'Verify and package the published CT-FM v12 8 x 8 local lesion localization probes.'

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from raw_encoder_lesion import ROOT, SOURCES, lesions, rows

sys.path.insert(0, str(ROOT / "release/proj2rep"))
from proj2rep.lesion import local_scores

MODEL = "raw_encoder_v12_grid8"
OUT = ROOT / "results/fine_grid_probe_v12"
RELEASE = ROOT / "release/proj2rep/proj2rep/weights"
TASKS = (("nodule", "C", "chest: nodule in region"), ("liver", "L", "abdomen: liver lesion in region"))


def fit(x, y, path):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
    model.fit(x, y)
    scale, clf = model.steps[0][1], model.steps[1][1]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, grid=8, coef=clf.coef_[0], intercept=clf.intercept_[0],
                        mean=scale.mean_, scale=scale.scale_)
    tmp.replace(path)
    return model


def ap_interval(table, draws=1000):
    """Patient-cluster AP percentiles using cumulative counts at positive score thresholds."""
    patients, inverse = np.unique(table.patient, return_inverse=True)
    by_fold = table.drop_duplicates("patient").set_index("patient").loc[patients, "fold"].to_numpy()
    rng = np.random.default_rng(20261202)
    weights = np.zeros((draws + 1, len(patients)), dtype=float)
    weights[0] = 1
    for fold in sorted(set(by_fold)):
        ids = np.flatnonzero(by_fold == fold)
        weights[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
    scores = table.score.to_numpy()
    positive = table.lesion.to_numpy(dtype=bool)
    thresholds = np.unique(scores[positive])[::-1]
    true_counts = np.empty((len(patients), len(thresholds)))
    total_counts = np.empty_like(true_counts)
    for i in range(len(patients)):
        select = inverse == i
        for array, mask in ((true_counts, select & positive), (total_counts, select)):
            values = np.sort(scores[mask])
            array[i] = len(values) - np.searchsorted(values, thresholds)
    tp = weights @ true_counts
    ranked = weights @ total_counts
    precision = np.divide(tp, ranked, out=np.zeros_like(tp), where=ranked > 0)
    new_true = np.diff(tp, axis=1, prepend=0)
    valid = tp[:, -1] > 0
    values = (new_true[valid] * precision[valid]).sum(axis=1) / tp[valid, -1]
    np.testing.assert_allclose(values[0], average_precision_score(positive, scores), rtol=1e-12)
    return float(values[0]), *np.quantile(values[1:], [0.025, 0.975]), int(valid[1:].sum())


def evaluate_fold(fold, frame, features):
    predictions, checks = [], []
    for task, region, _ in TASKS:
        select = frame.region.eq(region) & frame.lesion.notna()
        tr = select & frame.fold.ne(fold)
        te = select & frame.fold.eq(fold)
        train_patients = set(frame.loc[tr, "patient"])
        held_patients = set(frame.loc[te, "patient"])
        if train_patients & held_patients:
            raise ValueError("Patient overlap across training and evaluation")
        path = OUT / f"{task}_fold{fold}.npz"
        m = fit(features["image_full"][tr], frame.lesion[tr], path)
        with np.load(path) as weights:
            for source, data in features.items():
                
                held_rows = (frame.region.eq(region) & frame.fold.eq(fold)).to_numpy()
                slabs = data[held_rows].reshape(-1, 64, 512)
                available = np.isfinite(slabs[:, 0, 0])
                scores = np.full((len(slabs), 64), np.nan)
                scores[available] = local_scores(slabs[available], weights).reshape(-1, 64)
                pred = frame.loc[held_rows, ["patient", "fold", "cell", "fraction", "lesion"]].copy()
                pred["score"] = scores.ravel()
                pred = pred.dropna()
                native = m.predict_proba(data[pred.index])[:, 1]
                err = float(np.max(np.abs(native - pred.score.to_numpy())))
                if not np.allclose(native, pred.score, rtol=0, atol=5e-6):
                    raise ValueError(f"Saved and fitted models differ by {err}")
                pred["task"], pred["source"] = task, source
                predictions.append(pred)
                checks.append(dict(task=task, fold=fold, source=source, train_patients=len(train_patients),
                                   test_patients=pred.patient.nunique(), overlap=len(train_patients & held_patients),
                                   labeled_regions=len(pred), max_reload_error=err))
        print(f"Verified {task}, fold {fold}", flush=True)
    return predictions, checks


def report_scores(predictions, published, published_names):
    metrics = []
    all_scores = pd.concat(predictions, ignore_index=True)
    all_scores.to_csv(OUT / "held_out_scores.csv.gz", compression="gzip", index=False)
    for (task, s), rows_ in all_scores.groupby(["task", "source"]):
        auroc = roc_auc_score(rows_.lesion, rows_.score)
        previous = published[published_names[task]][s]
        if abs(auroc - previous["auroc"]) > 0.0005 or previous["patients"] != rows_.patient.nunique() or previous["positives"] != rows_.lesion.sum():
            raise ValueError(f"Mismatch with archived benchmark: {task} {s}, current={auroc}, archive={previous}")
        ap, ap_low, ap_high, n_boot = ap_interval(rows_)
        metrics.append(dict(task=task, source=s, patients=rows_.patient.nunique(), positive_regions=int(rows_.lesion.sum()),
                            regions=len(rows_), auroc=auroc, archived_auroc=previous["auroc"],
                            archived_ci_low=previous["low"], archived_ci_high=previous["high"],
                            prevalence=rows_.lesion.mean(), average_precision=ap, ap_ci_low=ap_low,
                            ap_ci_high=ap_high, valid_draws=n_boot))
    report = pd.DataFrame(metrics)
    report.to_csv(OUT / "held_out_metrics.csv", index=False)
    print(report.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frame, feats = rows(MODEL, lesions(8))
    if frame.groupby("patient").fold.nunique().max() != 1 or set(frame.fold) != set(range(5)):
        raise ValueError("Expected five patient-disjoint folds")
    if not np.array_equal(frame.cell, np.tile(np.arange(64), len(frame) // 64)):
        raise ValueError("Expected 64 row-major cells per slab")
    published = json.loads((ROOT / "results" / MODEL / "lesion.json").read_text())
    published_names = {task: key for task, _, key in TASKS}
    predictions, checks = [], []
    with threadpool_limits(limits=args.threads):
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(evaluate_fold, fold, frame, feats) for fold in range(5)]
            for job in jobs:
                preds, fold_checks = job.result()
                predictions.extend(preds)
                checks.extend(fold_checks)
        pd.DataFrame(checks).to_csv(OUT / "reload_checks.csv", index=False)
        report_scores(predictions, published, published_names)
        RELEASE.mkdir(exist_ok=True)
        for task, body, _ in TASKS:
            tr = frame.region.eq(body) & frame.lesion.notna()
            fit(feats["image_full"][tr], frame.lesion[tr], RELEASE / f"{task}_grid8.npz")
            print(f"Refitted {task} on {frame.loc[tr, 'patient'].nunique()} routine-dose image examinations", flush=True)


if __name__ == "__main__":
    main()
