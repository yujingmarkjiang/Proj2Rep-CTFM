"""Patient-paired bootstrap of measurement and frozen-teacher R² on a common slab grid."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["dose_1", "dose_0.25", "dose_0.1", "dose_0.05", "dose_0.025", "views_2", "views_4", "views_8"]


def fold_targets(model):
    targets = {}
    for fold in range(5):
        with np.load(ROOT / "results" / model / f"fold{fold}.npz") as f:
            ids, z, embeddings = f["patient"], f["z0"], f["image_full"]
        for patient in np.unique(ids):
            if patient in targets:
                raise ValueError(f"{patient} appears in multiple held-out folds")
            mask = ids == patient
            targets[patient] = (z[mask], embeddings[mask])
    return targets


def patient_stats(path, reference):
    with np.load(path) as f:
        target = f["image_full"].astype(np.float64)
        np.testing.assert_array_equal(f["z0"], reference[0])
        np.testing.assert_array_equal(target, reference[1])
        errors = []
        for condition in CONDITIONS:
            for route in ["raw", "plain"]:
                pred = f[f"{route}_{condition}"]
                if pred.shape != target.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid {path.stem} {condition} {route}")
                errors.append(np.square(target - pred).sum(axis=0))
    return len(target), target.sum(axis=0), np.square(target).sum(axis=0), np.stack(errors)


def region_scores(stats, draws):
    
    n, sums, squares, errors = map(np.stack, zip(*stats, strict=True))
    scores = []
    for weights in np.array_split(draws, (len(draws) + 63) // 64):
        variance = weights @ squares - (weights @ sums) ** 2 / (weights @ n)[:, None]
        if not (variance > 0).all():
            raise ValueError("Nonpositive target variance in a bootstrap draw")
        sse = (weights @ errors.reshape(len(n), -1)).reshape(len(weights), len(CONDITIONS), 2, -1)
        scores.append((1 - sse / variance[:, None, None, :]).mean(axis=-1))
    return np.concatenate(scores)


def main(model):
    out = ROOT / "results" / f"{model}_stress"
    targets = fold_targets(model)
    paths = sorted(p for p in (out / "patients").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if set(targets) != {p.stem for p in paths}:
        raise ValueError("Patient archives do not match the five held-out folds")
    with ThreadPoolExecutor(max_workers=12) as pool:
        stats = dict(
            zip(
                [p.stem for p in paths],
                pool.map(lambda p: patient_stats(p, targets[p.stem]), paths),
                strict=True,
            )
        )
    baseline = pd.read_csv(out / "summary.csv").set_index(["region", "condition", "pipeline"])
    rng = np.random.default_rng(20261202)
    rows = []
    for region, prefix in [("chest", "C"), ("abdomen", "L")]:
        patients = [s for p, s in stats.items() if p.startswith(prefix)]
        n = len(patients)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=2000)
        scores = region_scores(patients, np.vstack([np.ones(n), draws]))
        for i, cond in enumerate(CONDITIONS):
            for j, pipe in enumerate(["raw", "plain"]):
                ref = baseline.loc[(region, cond, pipe)]
                assert int(ref.patients) == n
                np.testing.assert_allclose(scores[0, i, j], ref.r2, atol=3e-5, rtol=1e-5)
            delta = scores[:, i, 0] - scores[:, i, 1]
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            rows.append(
                {
                    "region": region,
                    "patients": n,
                    "condition": cond,
                    "measurement": scores[0, i, 0],
                    "frozen": scores[0, i, 1],
                    "difference": delta[0],
                    "low": lo,
                    "high": hi,
                }
            )
    dest = out / "paired_teacher.csv"
    pd.DataFrame(rows).to_csv(dest.with_suffix(".csv.tmp"), index=False)
    dest.with_suffix(".csv.tmp").replace(dest)
    print(f"Verified {len(paths)} patients, {len(rows)} paired comparisons: {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dale_encoder_v12")
    main(parser.parse_args().model)
