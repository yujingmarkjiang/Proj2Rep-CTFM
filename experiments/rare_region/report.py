"""Paired patient-bootstrap comparison for a fixed set of out-of-fold predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parents[2] / "results/rare_region_v1"


def metric_draws(y, score, which, weights):
    """Use exact positive score thresholds, with half credit for AUROC ties."""
    thresholds = np.unique(score[y])[::-1]
    shape = (weights.shape[1], len(thresholds))
    positive_at = np.zeros(shape)
    negatives_ge = np.zeros(shape)
    negatives_equal = np.zeros(shape)
    n_neg = np.zeros(weights.shape[1])
    for i in range(len(n_neg)):
        mask = which == i
        pos = np.sort(score[mask & y])
        neg = np.sort(score[mask & ~y])
        positive_at[i] = np.searchsorted(
            pos, thresholds, side="right"
        ) - np.searchsorted(pos, thresholds)
        left = np.searchsorted(neg, thresholds)
        negatives_ge[i] = len(neg) - left
        negatives_equal[i] = np.searchsorted(neg, thresholds, side="right") - left
        n_neg[i] = len(neg)
    positive = weights @ positive_at
    enrolled = np.cumsum(positive, axis=1)
    above = weights @ negatives_ge
    total_negative = (weights @ n_neg)[:, None]
    precision = np.divide(
        enrolled,
        enrolled + above,
        out=np.zeros_like(enrolled),
        where=(enrolled + above) > 0,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ap = (positive * precision).sum(axis=1) / enrolled[:, -1]
        lower = total_negative - above + (weights @ negatives_equal) * 0.5
        auc = (positive * lower).sum(axis=1) / (enrolled[:, -1] * total_negative[:, 0])
    return np.column_stack((ap, auc))


def compare(group, draws=1000):
    patients, which = np.unique(group.patient, return_inverse=True)
    by_fold = (
        group.drop_duplicates("patient")
        .set_index("patient")
        .loc[patients, "fold"]
        .to_numpy()
    )
    rng = np.random.default_rng(20261202)
    weights = np.zeros((draws + 1, len(patients)), dtype=float)
    weights[0] = 1
    for fold in sorted(set(by_fold)):
        ids = np.flatnonzero(by_fold == fold)
        weights[1:, ids] = rng.multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=draws
        )
    y = group.lesion.to_numpy(dtype=bool)
    model_draws = []
    for model in ["baseline", "candidate"]:
        scores = group[model].to_numpy(dtype=float)
        values = metric_draws(y, scores, which, weights)
        for k in (0, 1, 2):
            w = weights[k, which]
            if np.isfinite(values[k]).all():
                np.testing.assert_allclose(
                    values[k],
                    [
                        average_precision_score(y, scores, sample_weight=w),
                        roc_auc_score(y, scores, sample_weight=w),
                    ],
                    atol=1e-12,
                )
        model_draws.append(values)
    baseline, candidate = model_draws
    diff = candidate - baseline
    stats = []
    for i, metric in enumerate(("average_precision", "AUROC")):
        row = {
            "metric": metric,
            "patients": len(patients),
            "positive_regions": y.sum(),
            "regions": len(y),
            "prevalence": y.mean(),
        }
        for label, sample in (
            ("baseline", baseline),
            ("candidate", candidate),
            ("difference", diff),
        ):
            a = sample[:, i]
            row[label] = a[0]
            row[label + "_ci_low"], row[label + "_ci_high"] = np.nanquantile(
                a[1:], [0.025, 0.975]
            )
        row["valid_draws"] = np.isfinite(diff[1:, i]).sum()
        stats.append(row)
    return stats


def report(scores):
    by_fold = []
    summary = []
    for (task, source), group in scores.groupby(["task", "source"]):
        summary.extend(dict(task=task, source=source, **row) for row in compare(group))
        for fold, part in group.groupby("fold"):
            for name in ("baseline", "candidate"):
                by_fold.append(
                    {
                        "task": task,
                        "source": source,
                        "fold": fold,
                        "model": name,
                        "patients": part.patient.nunique(),
                        "regions": len(part),
                        "positive_regions": int(part.lesion.sum()),
                        "average_precision": average_precision_score(
                            part.lesion, part[name]
                        ),
                        "auroc": roc_auc_score(part.lesion, part[name]),
                    }
                )
    pd.DataFrame(by_fold).to_csv(OUT / "per_fold.csv", index=False)
    results = pd.DataFrame(summary)
    results.to_csv(OUT / "comparison.csv", index=False)
    print(results.query("source == 'raw_low'").to_string(index=False), flush=True)


if __name__ == "__main__":
    report(pd.read_csv(OUT / "held_out_scores.csv.gz", float_precision="round_trip"))
