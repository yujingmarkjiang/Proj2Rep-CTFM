"""Paired patient-bootstrap comparison across seven completed full-view encoder repeats."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from train_raw_vs_image import patients as study_patients

RESULTS = ROOT / "results"
OUT = RESULTS / "seed_reproducibility_v1"
SEEDS = range(1, 8)
ROUTES = ("raw", "plain")
GROUPS = {
    "chest": ("chest, all", 99, 0.1),
    "abdomen GE": ("abdomen, GE", 49, 0.25),
    "abdomen Siemens": ("abdomen, Siemens", 49, 0.25),
}


def model_dir(route, seed):
    suffix = "" if seed == 1 else f"_seed{seed}"
    return RESULTS / f"{route}_encoder_v12{suffix}"


def group_of(patient):
    if patient.startswith("C"):
        return "chest"
    if not patient.startswith("L"):
        raise ValueError(f"Unknown body region for {patient}")
    path = (
        ROOT / "data/processed/ctpd_pairs_v1" / patient / "full_dose_projections.json"
    )
    vendor = json.loads(path.read_text())["manufacturer"].upper()
    if vendor.startswith("SIEMENS"):
        return "abdomen Siemens"
    if vendor.startswith("GE"):
        return "abdomen GE"
    raise ValueError(f"Unknown manufacturer {vendor}")


def fold_stats(fold):
    paths = [
        model_dir(route, seed) / f"fold{fold}.npz" for seed in SEEDS for route in ROUTES
    ]
    with np.load(paths[0]) as data:
        who, centres, target = (
            data["patient"],
            data["z0"],
            data["image_full"].astype(np.float64),
        )
    ids = np.unique(who)
    if (
        not np.isfinite(target).all()
        or not np.isfinite(centres).all()
        or target.shape != (len(who), 512)
    ):
        raise ValueError(f"Invalid target or slab locations in fold {fold}")
    if len(set(zip(who.tolist(), centres.tolist(), strict=True))) != len(who):
        raise ValueError(f"Duplicate patient/slab pairs in fold {fold}")
    indices = [np.flatnonzero(who == patient) for patient in ids]
    errors = np.empty((len(indices), len(paths), 512))
    direct_inputs = []
    audit = []
    for k, path in enumerate(paths):
        with np.load(path) as data:
            np.testing.assert_array_equal(who, data["patient"])
            np.testing.assert_array_equal(centres, data["z0"])
            other, pred = data["image_full"], data["raw_low"]
        if (
            pred.shape != target.shape
            or other.shape != target.shape
            or not np.isfinite(pred).all()
        ):
            raise ValueError(f"Invalid prediction or reference in {path}")
        target_drift = np.abs(other - target).max()
        if target_drift != 0:
            raise ValueError(f"Reference drift of {target_drift} in {path}")
        squared = np.square(pred - target)
        errors[:, k] = [squared[ix].sum(axis=0) for ix in indices]
        if k < 2:
            direct_inputs.append(pred)
        record = json.loads(path.with_suffix(".json").read_text())
        if record["steps"] != 16000 or record["train_patients"] != 197 - len(ids):
            raise ValueError(f"Unexpected training counts for {path}")
        audit.append(
            {
                "fold": fold,
                "seed": k // 2 + 1,
                "route": ROUTES[k % 2],
                "patients": len(ids),
                "slabs": len(who),
                "training_patients": record["train_patients"],
                "steps": record["steps"],
                "target_max_abs_difference": target_drift,
            }
        )
    rows = {
        p: (len(ix), target[ix].sum(0), np.square(target[ix]).sum(0), e)
        for p, ix, e in zip(ids, indices, errors, strict=True)
    }
    return rows, audit, (who, target, direct_inputs)


def group_bootstrap(ids, stats, rng):
    n, sums, squares, errors = map(np.stack, zip(*(stats[p] for p in ids), strict=True))
    draws = np.vstack(
        [
            np.ones(len(ids)),
            rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000),
        ]
    )
    scores = []
    for weights in np.array_split(draws, 32):
        variance = weights @ squares - (weights @ sums) ** 2 / (weights @ n)[:, None]
        if not (variance > 0).all():
            raise ValueError("Nonpositive target variance")
        sse = (weights @ errors.reshape(len(ids), -1)).reshape(
            len(weights), len(SEEDS), len(ROUTES), -1
        )
        scores.append((1 - sse / variance[:, None, None, :]).mean(-1))
    return np.concatenate(scores), int(n.sum())


def main():
    with ThreadPoolExecutor(max_workers=5) as pool:
        folds = list(pool.map(fold_stats, range(5)))
    stats = {}
    audit = []
    assignment = pd.concat([study_patients(body=letter)[0] for letter in ("C", "L")])
    for fold_id, (by_patient, records, _) in enumerate(folds):
        if set(assignment.loc[assignment.fold == fold_id, "patient"]) != set(
            by_patient
        ):
            raise ValueError(
                f"Mismatch with original held-out assignment in fold {fold_id}"
            )
        if set(by_patient) & set(stats):
            raise ValueError("Repeated patient in multiple held-out folds")
        stats.update(by_patient)
        audit.extend(records)
    if len(stats) != 197 or "L035" in stats:
        raise ValueError("Unexpected evaluation cohort")
    membership = {p: group_of(p) for p in stats}
    rng = np.random.default_rng(20261202)
    summary, per_seed, validation = [], [], []
    for group, (reference_key, n_patients, dose) in GROUPS.items():
        ids = sorted(p for p, label in membership.items() if label == group)
        if len(ids) != n_patients:
            raise ValueError(f"Wrong patient count in {group}")
        scores, slabs = group_bootstrap(ids, stats, rng)
        delta = scores[:, :, 0] - scores[:, :, 1]
        common = {
            "group": group,
            "patients": len(ids),
            "slabs": slabs,
            "dose_fraction": dose,
        }
        for seed, (raw, plain), gain in zip(SEEDS, scores[0], delta[0], strict=True):
            per_seed.append(
                {
                    **common,
                    "seed": seed,
                    "measurement": raw,
                    "image": plain,
                    "difference": gain,
                }
            )
        for i, route in enumerate(ROUTES):
            published = json.loads((model_dir(route, 1) / "by_group.json").read_text())[
                reference_key
            ]
            if published["patients"] != len(ids) or published["slabs"] != slabs:
                raise ValueError("Published seed-1 cohort differs")
            yy, xx = [], []
            for _, _, (who, target, preds) in folds:
                keep = np.isin(who, ids)
                yy.append(target[keep])
                xx.append(preds[i][keep].astype(float))
            y, x = np.concatenate(yy), np.concatenate(xx)
            direct = np.mean(
                1 - np.square(x - y).sum(0) / np.square(y - y.mean(0)).sum(0)
            )
            np.testing.assert_allclose(direct, scores[0, 0, i], atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                direct, published["tenth"]["estimate"], atol=5e-6, rtol=0
            )
            validation.append(
                {
                    **common,
                    "route": route,
                    "seed": 1,
                    "direct_r2": direct,
                    "sufficient_statistics_r2": scores[0, 0, i],
                    "published_r2": published["tenth"]["estimate"],
                }
            )
        low, high = np.quantile(delta[1:].mean(1), [0.025, 0.975])
        summary.append(
            {
                **common,
                "seeds": len(SEEDS),
                "measurement": scores[0, :, 0].mean(),
                "image": scores[0, :, 1].mean(),
                "difference": delta[0].mean(),
                "low": low,
                "high": high,
                "min_seed": delta[0].min(),
                "max_seed": delta[0].max(),
                "positive_seeds": int((delta[0] > 0).sum()),
            }
        )
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("summary", summary),
        ("per_seed", per_seed),
        ("fold_checks", audit),
        ("seed1_reconciliation", validation),
    ):
        path = OUT / f"{name}.csv"
        pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
    print(pd.DataFrame(summary).round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
