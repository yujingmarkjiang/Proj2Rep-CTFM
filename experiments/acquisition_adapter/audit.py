"""Cross-check patient splits and published statistics directly against the underlying fold archives."""

import functools
import hashlib
import json
import operator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "acquisition_adapter_v1"
STRIDES = [1, 2, 4, 8]
CONDITIONS = [
    "supplied_low",
    "routine",
    "dose_1",
    "dose_0.25",
    "dose_0.1",
    "dose_0.05",
    "dose_0.025",
    "views_2",
    "views_4",
    "views_8",
]


def read_fold(path):
    with np.load(path) as arr:
        return {
            key: arr[key]
            for key in ["patient", "z0", "image_full", "raw_low", "raw_full"]
        }


def mean_feature_r2(x, y):
    x, y = x.astype(float), y.astype(float)
    variance = np.square(y - y.mean(axis=0)).sum(axis=0)
    if np.min(variance) <= 0:
        raise ValueError("Constant reference channel")
    return 1 - np.mean(np.square(x - y).sum(axis=0) / variance)


def per_patient(fold, ids, condition, frozen, tuned, stress, stress_tuned, draw):
    x, y, tx, ty = [], [], [], []
    for p in ids:
        r = frozen["patient"] == p
        t = tuned["patient"] == p
        np.testing.assert_array_equal(frozen["z0"][r], tuned["z0"][t])
        if condition in ("supplied_low", "routine"):
            key = "raw_low" if condition == "supplied_low" else "raw_full"
            obs, ref = frozen[key][r], frozen["image_full"][r]
            fit, fit_ref = tuned[key][t], tuned["image_full"][t]
        else:
            reg, fin = stress[p], stress_tuned[p]
            np.testing.assert_array_equal(reg["z0"], fin["z0"])
            np.testing.assert_array_equal(reg["z0"], frozen["z0"][r])
            obs, ref = reg[f"raw_{condition}"], reg["image_full"]
            fit, fit_ref = (
                fin[f"raw_{fold}_n10_d{draw}__{condition}"],
                fin["image_full"],
            )
        assert np.isfinite(obs).all() and np.isfinite(fit).all()
        x.append(obs)
        y.append(ref)
        tx.append(fit)
        ty.append(fit_ref)
    return x, y, tx, ty


def open_stress(path, keys):
    with np.load(path) as data:
        return {k: data[k] for k in keys}


def direction(fold, design, archived, reported):
    manufacturer = "GE" if fold == 10 else "Siemens"
    test = set(design["test"])
    header_path = ROOT / "data/processed/ctpd_full_v1"
    for p in test:
        header = json.loads(
            (header_path / p / "full_dose_projections.json").read_text()
        )
        assert header["manufacturer"].upper().startswith(manufacturer.upper()), p
    common = set(design["common"]["C"] + design["common"]["L"])
    frozen = read_fold(RESULTS / f"raw_encoder_lomo12/fold{fold}.npz")
    assert set(frozen["patient"]) == test
    for letter in "CL":
        pool = set(design["pool"][letter])
        ids = set(design["common"][letter])
        assert (
            len(pool) == 20
            and not (pool & common)
            and (pool | ids) == {p for p in test if p.startswith(letter)}
        )
    hashpath = ROOT / f"checkpoints/raw_encoder_lomo12/fold{fold}.pt"
    with hashpath.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    keys = [f"raw_{condition}" for condition in CONDITIONS[2:]]
    keys_tuned = [
        f"raw_{fold}_n10_d{draw}__{c}" for c in CONDITIONS[2:] for draw in range(2)
    ]
    stress = {
        p: open_stress(
            RESULTS / "raw_encoder_lomo12_stress/patients" / f"{p}.npz",
            ["image_full", "z0", *keys],
        )
        for p in common
    }
    stress_tuned = {
        p: open_stress(
            RESULTS / f"fewshot_v12/stress/fold{fold}" / f"{p}.npz",
            ["image_full", "z0", *keys_tuned],
        )
        for p in common
    }
    rows, draws, boot = [], [], {}
    for draw in range(2):
        adapt = set(design["adapt"][f"10_{draw}"])
        path = RESULTS / f"fewshot_v12/raw_{fold}_n10_d{draw}"
        train_log = json.loads((path / f"fold{fold}.json").read_text())
        seen = set(train_log["patients_seen_in_batches"])
        assert set(train_log["adaptation_patients"]) == adapt and (seen & test) == adapt
        assert (
            set(train_log["evaluation_patients"]) == test - adapt
            and set(train_log["evaluation_patients_seen_in_batches"]) == set()
        )
        assert len(adapt) == 20 and not (seen & common) and train_log["steps"] == 1000
        tuned = read_fold(path / f"fold{fold}.npz")
        assert set(tuned["patient"]) == test - adapt
        for letter, region in [("C", "chest"), ("L", "abdomen")]:
            ids = sorted(design["common"][letter])
            stem = OUT / "heads" / f"{manufacturer}_{region}_draw{draw}"
            meta = json.loads(stem.with_suffix(".json").read_text())
            support = set(meta["support"])
            assert (
                support == {p for p in adapt if p.startswith(letter)}
                and len(support) == 10
                and not (support & common)
            )
            assert meta["sha256"] == checkpoint_hash
            with np.load(stem.with_suffix(".npz")) as z:
                h = dict(z)
            assert json.loads(str(h["metadata"])) == meta
            np.testing.assert_array_equal(h["view_strides"], STRIDES)
            for cond in CONDITIONS:
                xs, ys, us, uy = per_patient(
                    fold, ids, cond, frozen, tuned, stress, stress_tuned, draw
                )
                x, y, u, ref = map(np.concatenate, (xs, ys, us, uy))
                discrepancy = float(np.abs(y - ref).max())
                assert discrepancy < 0.5
                index = (
                    STRIDES.index(int(cond.removeprefix("views_")))
                    if cond.startswith("views_")
                    else 0
                )
                candidate = (
                    x
                    + h["bias"][index]
                    + (x - h["input_mean"][index]) @ h["matrix"][index]
                )
                benchmark = mean_feature_r2(u, ref)
                expected = float(archived.loc[(fold, region, cond, str(draw)), "r2"])
                np.testing.assert_allclose(benchmark, expected, atol=2e-7, rtol=0)
                rows.append(
                    {
                        "manufacturer": manufacturer,
                        "region": region,
                        "condition": cond,
                        "draw": draw,
                        "patients": len(ids),
                        "frozen": mean_feature_r2(x, y),
                        "fine_tuned": mean_feature_r2(u, y),
                        "adapter": mean_feature_r2(candidate, y),
                        "own_reference_fine_tune": benchmark,
                        "archive_difference": benchmark - expected,
                        "max_reference_drift": discrepancy,
                    }
                )
                if cond == "views_8":
                    
                    chunks = np.split(candidate, np.cumsum([len(a) for a in xs])[:-1])
                    errors = np.stack(
                        [
                            np.square(c.astype(float) - b).sum(0)
                            - np.square(v.astype(float) - b).sum(0)
                            for c, v, b in zip(chunks, us, ys, strict=True)
                        ]
                    )
                    center = y.mean(0, dtype=float)
                    centered = [b.astype(float) - center for b in ys]
                    sums = np.stack([b.sum(0) for b in centered])
                    squares = np.stack([(b * b).sum(0) for b in centered])
                    rng = np.random.default_rng([20261202, fold, ord(letter)])
                    w = rng.multinomial(
                        len(ids), np.full(len(ids), 1 / len(ids)), size=2000
                    )
                    variance = (
                        w @ squares
                        - (w @ sums) ** 2
                        / (w @ np.array([len(b) for b in ys]))[:, None]
                    )
                    boot.setdefault(region, []).append(
                        -np.mean((w @ errors) / variance, axis=1)
                    )
            draws.append(
                {
                    "fold": fold,
                    "manufacturer": manufacturer,
                    "region": region,
                    "draw": draw,
                    "n_support": len(support),
                    "n_evaluation": len(ids),
                    "support_finetune_match": True,
                    "evaluation_patients_seen": 0,
                    "base_sha256": checkpoint_hash,
                }
            )
    return rows, draws, [np.mean(arr, axis=0) for arr in boot.values()]


def main():
    design = json.loads((RESULTS / "fewshot/draws.json").read_text())
    assert not set(design["10"]["test"]) & set(design["11"]["test"])
    archived = pd.read_csv(
        RESULTS / "fewshot_summary_v12.csv", dtype={"N": str, "draw": str}
    )
    archived = archived.query(
        "N=='10' and route=='measurement' and eval_set=='common'"
    ).set_index(["direction", "region", "condition", "draw"], verify_integrity=True)
    reported = pd.read_csv(OUT / "agreement.csv").set_index(
        ["manufacturer", "region", "condition"], verify_integrity=True
    )
    with ThreadPoolExecutor(2) as pool, threadpool_limits(limits=3):
        jobs = [
            pool.submit(direction, f, design[str(f)], archived, reported)
            for f in (10, 11)
        ]
        group = [j.result() for j in jobs]
    records, checks, boots = zip(*group, strict=True)
    frame = pd.DataFrame(functools.reduce(operator.iadd, records, []))
    group_scores = (
        frame.groupby(["manufacturer", "region", "condition"])[
            ["frozen", "fine_tuned", "adapter"]
        ]
        .mean()
        .rename(columns={"frozen": "baseline"})
    )
    discrepancy = (group_scores - reported[group_scores.columns]).abs().max()
    assert discrepancy.max() < 2e-6, discrepancy
    overall = pd.read_csv(OUT / "overall.csv").set_index("condition")
    np.testing.assert_allclose(
        group_scores.groupby("condition").mean(),
        overall.loc[sorted(overall.index), group_scores.columns],
        atol=2e-6,
        rtol=0,
    )
    bounds = np.quantile(
        np.mean(functools.reduce(operator.iadd, boots, []), axis=0), [0.025, 0.975]
    )
    expected = overall.loc["views_8", ["vs_fine_tuning_low", "vs_fine_tuning_high"]]
    np.testing.assert_allclose(bounds, expected.to_numpy(float), atol=2e-6, rtol=0)
    frame.to_csv(OUT / "audit_draw_scores.csv", index=False)
    pd.DataFrame(functools.reduce(operator.iadd, checks, [])).to_csv(
        OUT / "audit_patient_splits.csv", index=False
    )
    print(
        f"{len(frame)} method comparisons checked against the archive, {len(group_scores)} condition/group averages and all equally weighted overall point estimates checked."
    )
    print("Maximum absolute group differences:", discrepancy.to_dict())
    print(
        "Largest archived point estimate discrepancy:",
        frame.archive_difference.abs().max(),
    )
    print(
        "Max deviation of fine-tune target from shared target:",
        frame.max_reference_drift.max(),
    )
    print("Primary paired interval:", bounds)


if __name__ == "__main__":
    main()
