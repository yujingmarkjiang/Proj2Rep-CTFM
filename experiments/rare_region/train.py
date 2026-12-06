"""Fit the prespecified probes and export their patient-disjoint predictions."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from model import scan_features, tree_scores
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from raw_encoder_lesion import SOURCES, lesions, rows

OUT = ROOT / "results/rare_region_v1"
BASE = ROOT / "results/fine_grid_probe_v12"
MAX_SAMPLE = 32768
TASKS = (("nodule", "C"), ("liver", "L"))


def learn_projection(x, train, rng):
    ids = np.flatnonzero(train)
    sample = x[rng.choice(ids, min(len(ids), MAX_SAMPLE), replace=False)].astype(
        np.float64
    )
    mean, scale = sample.mean(axis=0), sample.std(axis=0)
    scale[scale == 0] = 1
    sample -= mean
    sample /= scale
    _, vec = np.linalg.eigh(sample.T @ sample)
    proj = (vec[:, -32:][:, ::-1] / scale[:, None]).astype(np.float32)
    return proj, (-mean @ proj).astype(np.float32)


def training_rows(frame, train, rng):
    labels = frame.lesion.to_numpy()
    pos = np.flatnonzero(train & (labels == 1))
    neg = train & (labels == 0)
    case = frame.patient.isin(frame.iloc[pos].patient.unique()).to_numpy()
    first, second = np.flatnonzero(neg & case), np.flatnonzero(neg & ~case)
    count = min(int(neg.sum()), MAX_SAMPLE)
    nfirst = min(len(first), max(count - len(second), count // 2))
    negative = np.concatenate(
        (
            rng.choice(first, nfirst, replace=False),
            rng.choice(second, count - nfirst, replace=False),
        )
    )
    indices = np.r_[pos, negative]
    weight = np.ones(len(indices))
    weight[: len(pos)] = np.sqrt(len(negative) / len(pos))
    return indices, weight


def export_model(m, task, fold, proj, offset):
    trees = [tree[0].nodes for tree in m._predictors]
    nodes = np.zeros((len(trees), max(map(len, trees))), dtype=trees[0].dtype)
    for i, t in enumerate(trees):
        nodes[i, : len(t)] = t
    weights = {
        "nodes": nodes,
        "intercept": m._baseline_prediction.item(),
        "projection": proj,
        "offset": offset,
        "task": task,
    }
    path = OUT / f"{task}_{'all' if fold < 0 else f'fold{fold}'}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **weights)
    tmp.replace(path)
    return path


def run_fold(task, body, fold, frame, features):
    rng = np.random.default_rng(20261202 + fold)
    population = frame.region.eq(body).to_numpy()
    train = population & frame.fold.ne(fold).to_numpy()
    test = population & frame.fold.eq(fold).to_numpy()
    if set(frame.patient[train]) & set(frame.patient[test]):
        raise ValueError("A held-out patient also occurs in the training data")
    proj, offset = learn_projection(features["image_full"], train, rng)
    slabs = frame.iloc[::64].reset_index(drop=True)
    scans = slabs.groupby("patient").indices
    fractions = slabs.fraction.to_numpy()

    def design(source, take):
        design_rows = np.full((len(frame), 66), np.nan, np.float32)
        for ix in scans.values():
            if not take[ix[0] * 64]:
                continue
            cells = (ix[:, None] * 64 + np.arange(64)).ravel()
            values = features[source][cells].reshape(-1, 64, 512)
            if np.isnan(values).all():  
                continue
            design_rows[cells] = scan_features(values, fractions[ix], proj, offset)
        return design_rows

    selected, weights = training_rows(frame, train, rng)
    predictors = design("image_full", train)[selected]
    if not np.isfinite(predictors).all():
        raise ValueError("Missing routine-dose training predictors")
    m = HistGradientBoostingClassifier(
        max_iter=128,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=32,
        l2_regularization=10,
        max_bins=127,
        early_stopping=False,
        random_state=20261202,
    )
    m.fit(predictors, frame.lesion.to_numpy()[selected], sample_weight=weights)
    path = export_model(m, task, fold, proj, offset)
    frames = []
    with np.load(path) as restored:
        np.testing.assert_allclose(
            tree_scores(predictors[:512], restored),
            m.predict_proba(predictors[:512])[:, 1],
            atol=1e-12,
            rtol=0,
        )
        if fold >= 0:
            for source in SOURCES:
                features_held = design(source, test)
                include = test & np.isfinite(features_held[:, 0])
                design_held = features_held[include]
                scores = m.predict_proba(design_held)[:, 1]
                np.testing.assert_allclose(
                    tree_scores(design_held[::64], restored),
                    scores[::64],
                    atol=1e-12,
                    rtol=0,
                )
                data = frame.loc[
                    include, ["patient", "fold", "cell", "fraction", "lesion"]
                ].copy()
                data["task"], data["source"], data["candidate"] = task, source, scores
                frames.append(data)
    print(f"Fitted and checked {task} fold {fold}", flush=True)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frame, features = rows("raw_encoder_v12_grid8", lesions(8))
    if (
        frame.groupby("patient").fold.nunique().max() != 1
        or set(frame.fold) != set(range(5))
        or not np.array_equal(frame.cell, np.tile(np.arange(64), len(frame) // 64))
    ):
        raise ValueError(
            "Expected five patient-disjoint folds and row-major fine-grid cells"
        )
    with (
        threadpool_limits(limits=args.threads),
        ThreadPoolExecutor(args.workers) as pool,
    ):
        jobs = [
            pool.submit(run_fold, task, body, fold, frame, features)
            for fold in range(5)
            for task, body in TASKS
        ]
        scored = pd.concat(
            [tab for job in jobs for tab in job.result()], ignore_index=True
        )
        all_cells = scored[scored.source == "raw_low"].rename(
            columns={"candidate": "score"}
        )
        all_cells.to_csv(
            OUT / "raw_low_all_cells.csv.gz", compression="gzip", index=False
        )
        scored = scored.dropna(subset=["lesion"])
        keys = ["task", "source", "patient", "fold", "fraction", "cell", "lesion"]
        base = pd.read_csv(
            BASE / "held_out_scores.csv.gz", float_precision="round_trip"
        )
        paired = base.merge(
            scored, on=keys, validate="one_to_one", how="outer", indicator=True
        )
        if not paired._merge.eq("both").all():
            raise ValueError(
                f"Original and candidate assessment rows differ: {paired._merge.value_counts()}"
            )
        paired = paired.drop(columns="_merge").rename(columns={"score": "baseline"})
        paired.to_csv(OUT / "held_out_scores.csv.gz", compression="gzip", index=False)
        from report import report

        report(paired)
        final = [pool.submit(run_fold, t, b, -1, frame, features) for t, b in TASKS]
        for job in final:
            job.result()


if __name__ == "__main__":
    main()
