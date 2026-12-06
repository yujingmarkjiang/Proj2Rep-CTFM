"""Fit a patient-cross-validated ensemble, then evaluate its frozen context on later cycles."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from copd_curve_model import (
    ARMS,
    CKPT,
    COLUMNS,
    RESULT,
    REVISION,
    ROOT,
    WEIGHTS,
    blend,
    design,
    digest,
    load_checkpoint,
    predict_arm,
    save_json,
)
from evaluate_copd_baselines import load_records, metric_set
from prepare_copd_curves import BANK, CURVE_COLUMNS, cpu_budget

RECORDS = ROOT / "data/processed/nhanes_copd"
BASE = ROOT / "results/shared_lung_v1"


def cohort(split):
    rows = load_records(RECORDS / f"{split}.jsonl", split)
    bank = pd.read_csv(
        BANK / f"{split}.csv", index_col="patient_id", float_precision="round_trip"
    )
    x = design(rows, bank)
    post = np.array([r["target"]["post_fev1_fvc"] for r in rows])
    if not np.isfinite(post).all() or not np.array_equal(
        post < 0.70, [r["label"] for r in rows]
    ):
        raise ValueError("Continuous target and obstruction label disagree")
    return x, post


def worker(args):
    arm, train, post, folds, query, device, threads = args
    import torch

    torch.set_num_threads(threads)
    
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    with threadpool_limits(limits=threads):
        if query is not None:
            return predict_arm(arm, train, post, query, device, threads)
        oof = np.full(len(train), np.nan)
        for fit, val in folds:
            oof[val] = predict_arm(
                arm, train.iloc[fit], post[fit], train.iloc[val], device, threads
            )
        return oof


def run_arms(train, post, *, folds=None, query=None, cpus, gpus):
    
    from concurrent.futures import ThreadPoolExecutor

    ctx = mp.get_context("spawn")
    n = min(4, gpus)
    threads = max(1, (cpus - 3) // max(1, n))
    with (
        ProcessPoolExecutor(max_workers=max(1, n), mp_context=ctx) as pool,
        ThreadPoolExecutor(3) as cpu,
    ):
        
        results = {}

        def linear(arm):
            if query is not None:
                return predict_arm(arm, train, post, query)
            out = np.full(len(train), np.nan)
            for fit, val in folds:
                out[val] = predict_arm(arm, train.iloc[fit], post[fit], train.iloc[val])
            return out

        with threadpool_limits(limits=1):
            cheap = {arm: cpu.submit(linear, arm) for arm in ARMS[4:]}
            for start in range(0, 4, max(1, n)):
                pending = {}
                for i, arm in enumerate(ARMS[start : min(start + max(1, n), 4)]):
                    device = f"cuda:{i}" if n else "cpu"
                    args = (arm, train, post, folds, query, device, threads)
                    pending[arm] = pool.submit(worker, args)
                results.update({arm: f.result() for arm, f in pending.items()})
            results.update({arm: f.result() for arm, f in cheap.items()})
    predictions = np.column_stack([results[arm] for arm in ARMS])
    if not np.isfinite(predictions).all() or np.any(
        (predictions < 0) | (predictions > 1)
    ):
        raise ValueError("Invalid component predictions")
    return predictions


def fit_weights(y, preds, indices):
    p = preds[:, indices]
    equal = np.full(p.shape[1], 1 / p.shape[1])

    def objective(w):
        return np.mean((p @ w - y) ** 2) + 0.001 * ((w - equal) ** 2).sum()

    fit = minimize(
        objective,
        equal,
        method="SLSQP",
        bounds=[(0, 1)] * len(equal),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        tol=1e-12,
    )
    if not fit.success:
        raise ValueError(fit.message)
    out = np.zeros(preds.shape[1])
    out[indices] = fit.x
    return out.tolist()


def fit(cpus, gpus):
    train, post = cohort("train")
    folds = list(
        StratifiedKFold(5, shuffle=True, random_state=937).split(train, post < 0.70)
    )
    oof = run_arms(train, post, folds=folds, cpus=cpus, gpus=gpus)
    CKPT.mkdir(exist_ok=True, parents=True)
    RESULT.mkdir(exist_ok=True, parents=True)
    complete = train[CURVE_COLUMNS].notna().all(axis=1).to_numpy()
    weights = {
        "curve": fit_weights(
            post[complete] < 0.7, oof[complete], list(range(len(ARMS)))
        ),
        "clinical": fit_weights(
            post < 0.7, oof, [i for i, a in enumerate(ARMS) if a.startswith("clinical")]
        ),
    }
    context = CKPT / "context.csv"
    train.assign(post_ratio=post).to_csv(context, index_label="patient_id")
    audit = pd.DataFrame(oof, columns=ARMS, index=train.index)
    for i, (_, val) in enumerate(folds):
        audit.loc[train.index[val], "fold"] = i
    audit.to_csv(RESULT / "training_oof.csv", index_label="patient_id")
    save_json(
        CKPT / "selection.json",
        dict(
            arms=list(ARMS),
            columns=COLUMNS,
            weights=weights,
            tabicl_version="2.2.0",
            encoder_revision=REVISION,
            weight_sha256=WEIGHTS,
            context_sha256=digest(context),
            fitting_patients=len(train),
            fold_seed=937,
            num_folds=5,
            primary_metric="Brier score",
            threshold=0.5,
            fit_split="train",
            cpus=cpus,
            gpus=gpus,
            source_sha256={
                p.name: digest(p)
                for p in [
                    Path(__file__),
                    Path(__file__).with_name("copd_curve_model.py"),
                    Path(__file__).with_name("prepare_copd_curves.py"),
                    RECORDS / "train.jsonl",
                    BANK / "train.csv",
                ]
            },
        ),
    )
    print("Saved training-only selection", weights, flush=True)


def evaluate(cpus, gpus):
    cfg, train, post = load_checkpoint()
    for split in ["validation", "test"]:
        query, truth = cohort(split)
        if len(train.index.intersection(query.index)):
            raise ValueError("Cohorts overlap")
        comps = run_arms(train, post, query=query, cpus=cpus, gpus=gpus)
        p = blend(comps, cfg["weights"], query)
        frame = pd.DataFrame(comps, columns=ARMS, index=query.index)
        frame["ensemble"] = p
        frame["clinical_blend"] = comps @ cfg["weights"]["clinical"]
        baselines = pd.read_csv(BASE / "copd_baselines" / f"{split}_predictions.csv")
        for model, group in baselines.dropna(subset=["probability"]).groupby("model"):
            group = group.set_index("patient_id").loc[query.index]
            if not np.array_equal(group.label, truth < 0.7):
                raise ValueError("Baseline targets disagree")
            frame["saved_" + model] = group.probability
        name = (
            "development_evaluation" if split == "validation" else "held_out_evaluation"
        )
        prev = json.loads((BASE / f"{name}.json").read_text())
        pred = (prev["validation"] if split == "validation" else prev)[
            "copd_predictions"
        ]
        frame["saved_shared"] = (
            pd.DataFrame(pred)
            .set_index("patient_id")
            .loc[query.index, "copd_probability"]
        )
        if split == "validation":
            from scipy.special import expit

            
            path = (
                ROOT
                / "results/flexible_trajectory_v3/validation_eval/predictions_epoch_000.jsonl"
            )
            expanded = pd.read_json(path, lines=True)
            expanded = (
                expanded[expanded.task == "copd"]
                .set_index("patient_id")
                .loc[query.index]
            )
            if not np.array_equal(expanded.label, truth < 0.70):
                raise ValueError("Expanded-head comparison targets disagree")
            frame["saved_expanded_head"] = expit(expanded.copd_logit)
        if frame.isna().any().any():
            raise ValueError("Missing comparator prediction")
        y = truth < 0.70
        metrics = {k: metric_set(y, v >= 0.5, v) for k, v in frame.items()}
        rng = np.random.default_rng(937)
        sample = rng.integers(len(y), size=(10000, len(y)))
        comparisons = {}
        for ref in ["saved_shared", "saved_clinical_logistic", "clinical_blend"]:
            difference = (p - y) ** 2 - (frame[ref].to_numpy() - y) ** 2
            comparisons[ref] = dict(
                mean=float(difference.mean()),
                ci95=np.quantile(
                    difference[sample].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            )
        frame.assign(label=y.astype(int)).to_csv(
            RESULT / f"{split}_predictions.csv", index_label="patient_id"
        )
        save_json(
            RESULT / f"{split}_metrics.json",
            dict(
                patients=len(y),
                curve_patients=int(query[CURVE_COLUMNS].notna().all(axis=1).sum()),
                selection_sha256=digest(CKPT / "selection.json"),
                metrics=metrics,
                paired_brier_difference=comparisons,
            ),
        )
        print(
            split,
            metrics["ensemble"]["brier"],
            metrics["ensemble"]["auroc"],
            comparisons,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--cpus", type=int, default=cpu_budget())
    parser.add_argument("--gpus", type=int, default=None)
    args = parser.parse_args()
    import torch

    gpus = torch.cuda.device_count() if args.gpus is None else args.gpus
    if not 0 <= gpus <= torch.cuda.device_count() or args.cpus < 1:
        parser.error("Invalid resource request")
    (fit if args.stage == "fit" else evaluate)(args.cpus, gpus)
