"""Fit routine-dose feature offsets and evaluate them on the locked few-shot splits."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "release/proj2rep"))
import fewshot_adaptation as fs
from proj2rep.feature_offset import exam_residual

OUT = ROOT / "results/site_calibration_v12"
CONDITIONS = ["supplied_low", "routine", "dose_0.025", "views_8"]


def evaluate_group(fold, letter, design, archived):
    region = {"C": "chest", "L": "abdomen"}[letter]
    manufacturer = {10: "GE", 11: "Siemens"}[fold]
    pool = set(design["pool"][letter])
    ids = sorted(design["common"][letter])
    if (
        len(pool) != 20
        or pool.intersection(ids)
        or set(ids) | pool != {p for p in design["test"] if p.startswith(letter)}
    ):
        raise ValueError(
            f"Inconsistent calibration/evaluation split for {manufacturer} {region}"
        )
    store = fs.Store(dict.fromkeys(design["test"], fold))

    def inputs(p, condition, n=0, draw=0):
        x, y = store.get(fold, "measurement", n, draw, condition, p)
        return x.astype(np.float64), y.astype(np.float64)

    patient_offsets = {}
    for p in sorted(pool):
        x, y = inputs(p, "routine")
        patient_offsets[p] = exam_residual(x, y)
    rng = np.random.default_rng([20261202, fold, ord(letter)])
    weights = np.vstack(
        [
            np.ones(len(ids)),
            rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 2000),
        ]
    )

    def scores(pairs):
        return fs.r2s([fs.sums(x, y) for x, y in pairs], weights)[0]

    rows = []
    offsets = {}
    for condition in CONDITIONS:
        pairs = [inputs(p, condition) for p in ids]
        base = scores(pairs)
        counts = fs.DRAWS if condition == "supplied_low" else [10]
        for n in counts:
            adapted, tuned, archived_tuned = [], [], []
            for draw in range(fs.DRAWS[n]):
                calibration = [
                    p for p in design["adapt"][f"{n}_{draw}"] if p.startswith(letter)
                ]
                if (
                    len(calibration) != n
                    or len(set(calibration)) != n
                    or not set(calibration) <= pool
                ):
                    raise ValueError("Invalid calibration draw")
                offset = np.mean([patient_offsets[p] for p in calibration], axis=0)
                offsets[f"n{n}_d{draw}"] = offset
                adapted.append(scores([(x + offset, y) for x, y in pairs]))
                tuned_pairs = [inputs(p, condition, n, draw) for p in ids]
                archived_tuned.append(scores(tuned_pairs)[0])
                
                tuned.append(
                    scores(
                        [
                            (prediction, target)
                            for (prediction, _), (_, target) in zip(
                                tuned_pairs, pairs, strict=True
                            )
                        ]
                    )
                )
            calibrated = np.mean(adapted, axis=0)
            finetuned = np.mean(tuned, axis=0)
            prior = archived.loc[fold, region, condition, str(n), "mean"]
            np.testing.assert_allclose(
                [np.mean(archived_tuned), base[0]],
                [prior.r2, prior.r2_n0],
                atol=1e-8,
                rtol=0,
            )
            row = {
                "manufacturer": manufacturer,
                "region": region,
                "condition": condition,
                "n_calibration": n,
                "n_evaluation": len(ids),
                "draws": len(adapted),
            }
            for key, values in (
                ("baseline", base),
                ("calibrated", calibrated),
                ("fine_tuned", finetuned),
                ("gain", calibrated - base),
                ("vs_fine_tuning", calibrated - finetuned),
            ):
                row[key] = values[0]
                row[key + "_low"], row[key + "_high"] = np.quantile(
                    values[1:], [0.025, 0.975]
                )
            rows.append(row)
    np.savez_compressed(OUT / f"offset_{manufacturer}_{region}.npz", **offsets)
    return rows


def main():
    fs.set_version(12)
    design = fs.design()
    archived = pd.read_csv(fs.SUMMARY, dtype={"N": str, "draw": str}).query(
        "eval_set == 'common' and route == 'measurement'"
    )
    archived = archived.set_index(["direction", "region", "condition", "N", "draw"])
    OUT.mkdir(exist_ok=True, parents=True)
    split = json.loads(fs.DRAWS_FILE.read_text())
    if split != design:
        raise ValueError("Published few-shot splits changed")
    with threadpool_limits(limits=3), ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(evaluate_group, fold, letter, design[str(fold)], archived)
            for fold in (10, 11)
            for letter in "CL"
        ]
        data = pd.DataFrame([row for job in jobs for row in job.result()])
    tmp = OUT / "agreement.tmp.csv"
    data.to_csv(tmp, index=False)
    tmp.replace(OUT / "agreement.csv")
    print(data.query("n_calibration == 10").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
