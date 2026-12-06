'Fit or apply a fold-isolated, image-trained CT regional context probe.'

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from raw_encoder_lesion import ROOT, SOURCES, lesions, rows

OUT = ROOT / "results/regional_context_v12"
TASKS = (("nodule", "C", "lesion"), ("liver", "L", "lesion"), ("metastasis", "L", "metastasis"))
N_COMPONENTS = 64
BOOT_SEED = 20261202


def design(regions, fraction, center, basis):
    """Build features for one complete scan, preserving its original slab and cell order."""
    fraction = np.asarray(fraction)
    if regions.ndim != 3 or regions.shape[1:] != (16, len(center)) or fraction.shape != (len(regions),):
        raise ValueError("Expected one scan with 16 regional embeddings per slab and one fraction per slab")
    if len(fraction) == 0 or np.unique(fraction).size != len(fraction) or not np.isfinite(fraction).all():
        raise ValueError("Expected distinct finite slab positions")
    order = np.argsort(fraction)
    local = (regions[order] - center) @ basis
    prior = np.maximum(0, np.arange(len(order)) - 1)
    after = np.minimum(len(order) - 1, np.arange(len(order)) + 1)
    prior[0], after[-1] = after[0], prior[-1]
    axial = local - 0.5 * (local[prior] + local[after])
    regional = local - local.mean(axis=0)
    cell = np.broadcast_to(np.eye(16, dtype=np.float32), (len(order), 16, 16))
    z = fraction[order, None, None].astype(np.float32)
    return np.concatenate((local, axial, regional, cell, cell * z, cell * z**2), axis=-1)[np.argsort(order)]


def score(x, coef, offset):
    return expit(np.asarray(x) @ coef + offset)


def fit_logistic(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
    model.fit(x, y)
    scale, clf = model.steps[0][1], model.steps[1][1]
    coef = clf.coef_[0] / scale.scale_
    return coef, clf.intercept_[0] - scale.mean_ @ coef


def metric_samples(y, score_values, patient, weights):
    """Compute weighted AUROC and average precision at exact score thresholds, including ties."""
    order = np.argsort(-score_values, kind="stable")
    unique_start = np.r_[0, 1 + np.flatnonzero(np.diff(score_values[order]))]
    y = y[order]
    patient = patient[order]
    result = []
    for w in weights:
        row_weight = w[patient]
        pos = np.add.reduceat(row_weight * y, unique_start)
        neg = np.add.reduceat(row_weight * (1 - y), unique_start)
        tp, fp = np.cumsum(pos), np.cumsum(neg)
        if tp[-1] == 0 or fp[-1] == 0:
            result.append((np.nan, np.nan))
            continue
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=tp + fp > 0)
        result.append((neg @ (tp - pos / 2) / (tp[-1] * fp[-1]), pos @ precision / tp[-1]))
    return np.asarray(result)


def compare(block, reps):
    patients, inverse = np.unique(block.patient, return_inverse=True)
    by_fold = block.drop_duplicates("patient").set_index("patient").loc[patients, "fold"].to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    weights = np.zeros((reps + 1, len(patients)), int)
    weights[0] = 1
    for fold in sorted(set(by_fold)):
        ids = np.flatnonzero(by_fold == fold)
        weights[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps)
    y = block.label.to_numpy(dtype=int)
    base = metric_samples(y, block.baseline.to_numpy(), inverse, weights)
    cand = metric_samples(y, block.context.to_numpy(), inverse, weights)
    estimates = []
    with_positive = int(block.groupby("patient").label.max().sum())
    for i, metric in enumerate(("AUROC", "average_precision")):
        diff = cand[:, i] - base[:, i]
        lo, hi = np.nanquantile(diff[1:], [0.025, 0.975])
        estimates.append(dict(metric=metric, patients=len(patients), patients_with_positive=with_positive,
                              patients_without_positive=len(patients) - with_positive,
                              regions=len(block), positive_regions=int(y.sum()), negative_regions=int(len(y) - y.sum()),
                              baseline=base[0, i], context=cand[0, i], difference=diff[0],
                              difference_ci_low=lo, difference_ci_high=hi, valid_draws=int(np.isfinite(diff[1:]).sum())))
    return estimates


def run(args):
    out = args.output
    (out / "models").mkdir(parents=True, exist_ok=True)
    frame, embeddings = rows("raw_encoder_v12", lesions(4))
    if frame.groupby("patient").fold.nunique().max() != 1 or set(frame.fold) != set(range(5)):
        raise ValueError("Expected five patient-disjoint folds")
    if not np.array_equal(frame.cell.to_numpy(), np.tile(np.arange(16), len(frame) // 16)):
        raise ValueError("Input cells must be in row-major slab order")
    all_scores = []
    for region in ("C", "L"):
        subset = frame.region.eq(region).to_numpy()
        info = frame.loc[subset].reset_index(drop=True)
        data = {s: arr[subset].reshape(-1, 16, 512) for s, arr in embeddings.items()}
        slabs = info.iloc[::16]
        index = slabs.groupby("patient").indices
        fractions = slabs.fraction.to_numpy()
        folds = info.fold.to_numpy()

        def fold_job(fold):
            train = folds != fold
            x = data["image_full"].reshape(-1, 512)[train]
            center = x.mean(axis=0, dtype=np.float64).astype(np.float32)
            x = x.astype(np.float64) - center
            _, vectors = np.linalg.eigh(x.T @ x)
            basis = np.ascontiguousarray(vectors[:, -N_COMPONENTS:][:, ::-1], dtype=np.float32)
            del x
            sources = ["image_full"] if fold < 0 else SOURCES
            contexts = {}
            for s in sources:
                dim = 3 * N_COMPONENTS + 3 * 16
                dest = np.full((len(slabs), 16, dim), np.nan, np.float32)
                for ix in index.values():
                    if s != "image_full" and folds[16 * ix[0]] != fold:
                        continue
                    values = data[s][ix]
                    if np.isnan(values).all():  
                        continue
                    if not np.isfinite(values).all():
                        raise ValueError(f"Incomplete regional features for {s} in one examination")
                    dest[ix] = design(values, fractions[ix], center, basis)
                contexts[s] = dest.reshape(-1, dim)
            predictions = []
            for name, body, target in TASKS:
                if body != region:
                    continue
                y = info[target].to_numpy()
                fit = train & np.isfinite(y)
                base_coef, base_offset = fit_logistic(data["image_full"].reshape(-1, 512)[fit], y[fit])
                coef, offset = fit_logistic(contexts["image_full"][fit], y[fit])
                tag = "all" if fold < 0 else f"fold{fold}"
                np.savez_compressed(out / "models" / f"{name}_{tag}.npz", center=center, basis=basis, coef=coef,
                                    offset=offset, base_coef=base_coef, base_offset=base_offset,
                                    train_patients=np.unique(info.patient.to_numpy(dtype=str)[train]))
                if fold < 0:
                    continue
                for s in sources:
                    test = (folds == fold) & np.isfinite(y) & np.isfinite(contexts[s][:, 0])
                    tab = info.loc[test, ["patient", "fold", "cell", "fraction"]].copy()
                    tab["task"], tab["source"], tab["label"] = name, s, y[test]
                    tab["baseline"] = score(data[s].reshape(-1, 512)[test], base_coef, base_offset)
                    tab["context"] = score(contexts[s][test], coef, offset)
                    predictions.append(tab)
            print(f"Fitted {region}, fold {fold}", flush=True)
            return predictions

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for scores in pool.map(fold_job, [0, 1, 2, 3, 4, -1]):
                all_scores.extend(scores)
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(out / "held_out_scores.csv.gz", compression="gzip", index=False)
    groups = list(scores.groupby(["task", "source"], sort=True))

    def summarize(group):
        (task, source), values = group
        return [dict(task=task, source=source, **r) for r in compare(values, args.draws)]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        report = pd.DataFrame([r for group in pool.map(summarize, groups) for r in group])
    report.to_csv(out / "comparison.csv", index=False)
    print(report[report.source == "raw_low"].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--workers", type=int, default=3)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--draws", type=int, default=1000)
    train.add_argument("--output", type=Path, default=OUT)
    infer = commands.add_parser("predict")
    for key in ("model", "scan", "output"):
        infer.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.command == "train":
        with threadpool_limits(limits=args.threads):
            run(args)
    else:
        with np.load(args.model) as m, np.load(args.scan) as scan:
            regions = scan["regions"]
            design_matrix = design(regions, scan["fraction"], m["center"], m["basis"])
            np.savez_compressed(args.output, context=score(design_matrix, m["coef"], m["offset"]),
                                baseline=score(regions, m["base_coef"], m["base_offset"]))


if __name__ == "__main__":
    main()
