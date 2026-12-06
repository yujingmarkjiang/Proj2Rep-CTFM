#!/usr/bin/env python3
"""Locked small-cohort longitudinal FVC comparison with nested patient folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.advanced_longitudinal import (
    fit_clinical_prior,
    fit_variance_components,
    forecast_joint,
    prior_slope,
)
from lungct.trajectory import estimate_noise


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def patient_folds(records, n=3, seed=20261156):
    ordered = sorted(
        records,
        key=lambda r: hashlib.sha256(f"{seed}:{r['patient_id']}".encode()).hexdigest(),
    )
    return [ordered[k::n] for k in range(n)]


def specifications():
    return (
        [
            {"family": "clinical_state_original", "key": "original"},
            {"family": "mixed_random_slope", "key": "mixed"},
        ]
        + [
            {
                "family": "local_linear_trend",
                "key": f"diffusion_{q}",
                "process_noise_ml2_per_year3": q**2,
            }
            for q in (100, 300, 600)
        ]
        + [
            {
                "family": "matern_gp",
                "key": f"matern_{length}_{amplitude}",
                "gp_length_years": length,
                "gp_amplitude_noise_multiplier": amplitude,
            }
            for length in (0.25, 0.5, 1.0)
            for amplitude in (0.5, 1.5)
        ]
    )


def make_artifact(prior, noise, spec, train_ids):
    artifact = {
        **prior,
        **noise,
        **spec,
        "training_patient_ids": sorted(train_ids),
        "intervals_calibrated": False,
    }
    if spec["family"] == "matern_gp":
        artifact["gp_amplitude_ml"] = (
            noise["measurement_sd_ml"] * spec["gp_amplitude_noise_multiplier"]
        )
    return artifact


def forecast_rows(records, artifact, fold, model=None):
    rows = []
    for record in records:
        targets = sorted(record["targets"], key=lambda r: r["week"])
        common = {
            r["week"]
            for r in targets
            if targets[1]["week"] + 4 <= r["week"] <= record["landmark_week"] + 52
        }
        for updates in (0, 1, 2):
            history = targets[:updates]
            landmark = history[-1]["week"] if history else record["landmark_week"]
            future = [r for r in targets if 4 <= r["week"] - landmark <= 52]
            if not future:
                continue
            weeks = [r["week"] for r in future]
            if model == "latest_persistence":
                known = history[-1]["fvc_ml"] if history else record["baseline_fvc_ml"]
                means = np.full(len(future), known)
                std = np.full(len(future), artifact["persistence_sd_ml"])
            else:
                prediction = forecast_joint(record, history, weeks, artifact)
                means, std = prediction["mean_ml"], prediction["predictive_sd_ml"]
            for i, target in enumerate(future):
                rows.append(
                    {
                        "patient_id": record["patient_id"],
                        "outer_fold": fold,
                        "updates": updates,
                        "landmark_week": landmark,
                        "baseline_week": record["baseline_week"],
                        "baseline_fvc_ml": record["baseline_fvc_ml"],
                        "target_week": target["week"],
                        "target_ml": target["fvc_ml"],
                        "prediction_ml": float(means[i]),
                        "predictive_sd_ml": float(std[i]),
                        "model": model or artifact["family"],
                        "known_fvc_ml": history[-1]["fvc_ml"]
                        if history
                        else record["baseline_fvc_ml"],
                        "known_fvc_week": history[-1]["week"]
                        if history
                        else record["baseline_week"],
                        "common_future_target": target["week"] in common,
                        "training_only_parameters": True,
                        "intervals_calibrated": False,
                        "artifact_key": artifact.get("key", "persistence"),
                    }
                )
    return rows


def score(rows):
    frame = pd.DataFrame(rows)
    frame = frame.loc[frame.common_future_target].copy()
    frame["absolute_error"] = (frame.prediction_ml - frame.target_ml).abs()
    return float(
        frame.groupby(["patient_id", "updates"])
        .absolute_error.mean()
        .groupby("patient_id")
        .mean()
        .mean()
    )


def static_score(records, prior):
    errors = []
    for record in records:
        errors.append(
            np.mean(
                [
                    abs(
                        record["baseline_fvc_ml"]
                        + prior_slope(record, prior)
                        * (r["week"] - record["baseline_week"])
                        / 52
                        - r["fvc_ml"]
                    )
                    for r in record["targets"]
                ]
            )
        )
    return float(np.mean(errors))


def fit_persistence_sd(records):
    rows = forecast_rows(records, {"persistence_sd_ml": 1}, -1, "latest_persistence")
    frame = pd.DataFrame(rows)
    frame["error2"] = (frame.prediction_ml - frame.target_ml) ** 2
    return float(np.sqrt(frame.groupby("patient_id").error2.mean().mean()))


def inner_search(records, cfg, return_rows=False):
    specs = specifications()
    candidates, all_rows, original_static = [], [], {}
    for alpha in cfg["clinical_penalties"]:
        by_spec = {s["key"]: [] for s in specs}
        static = []
        for inner, held in enumerate(patient_folds(records)):
            held_ids = {r["patient_id"] for r in held}
            train = [r for r in records if r["patient_id"] not in held_ids]
            prior = fit_clinical_prior(train, alpha)
            noise = fit_variance_components(train, prior)
            original = estimate_noise(train)
            static.append((len(held), static_score(held, prior)))
            for spec in specs:
                artifact = make_artifact(
                    prior,
                    original if spec["key"] == "original" else noise,
                    spec,
                    [r["patient_id"] for r in train],
                )
                rows = forecast_rows(held, artifact, -1)
                for row in rows:
                    row.update(inner_fold=inner, clinical_penalty=alpha)
                by_spec[spec["key"]].extend(rows)
        original_static[alpha] = sum(n * v for n, v in static) / sum(
            n for n, _ in static
        )
        for spec in specs:
            candidates.append(
                {
                    **spec,
                    "clinical_penalty": alpha,
                    "inner_common_mae_ml": score(by_spec[spec["key"]]),
                }
            )
            if return_rows:
                all_rows.extend(by_spec[spec["key"]])
    selected = {}
    for family in sorted({s["family"] for s in specs}):
        grid = [c for c in candidates if c["family"] == family]
        if family == "clinical_state_original":
            
            best_alpha = min(
                original_static, key=lambda alpha: (original_static[alpha], -alpha)
            )
            selected[family] = next(
                c for c in grid if c["clinical_penalty"] == best_alpha
            )
        else:
            selected[family] = min(
                grid,
                key=lambda c: (
                    c["inner_common_mae_ml"],
                    -c["clinical_penalty"],
                    c["key"],
                ),
            )
    chosen = min(
        selected.values(),
        key=lambda c: (c["inner_common_mae_ml"], c["family"], c["key"]),
    )
    return selected, chosen, candidates, all_rows


def fit_selected(records, choice):
    prior = fit_clinical_prior(records, choice["clinical_penalty"])
    noise = (
        estimate_noise(records)
        if choice["family"] == "clinical_state_original"
        else fit_variance_components(records, prior)
    )
    return make_artifact(prior, noise, choice, [r["patient_id"] for r in records])


def outer_worker(fold, train, held, cfg, output):
    with threadpool_limits(limits=1):
        selected, chosen, grid, inner_rows = inner_search(train, cfg, return_rows=True)
        save(
            output / f"fold_{fold}_selection.json",
            {
                "selected_by_family": selected,
                "selected_pipeline": chosen,
                "grid": grid,
                "training_patient_ids": [r["patient_id"] for r in train],
                "validation_patient_ids": [r["patient_id"] for r in held],
            },
        )
        predictions, artifacts = [], {}
        for family, choice in selected.items():
            artifact = fit_selected(train, choice)
            artifacts[family] = artifact
            save(output / f"fold_{fold}_{family}.json", artifact)
            predictions.extend(forecast_rows(held, artifact, fold))
        chosen_artifact = artifacts[chosen["family"]]
        save(output / f"fold_{fold}_selected.json", chosen_artifact)
        predictions.extend(
            forecast_rows(held, chosen_artifact, fold, "nested_selected")
        )
        persistence = {"persistence_sd_ml": fit_persistence_sd(train)}
        save(output / f"fold_{fold}_latest_persistence.json", persistence)
        predictions.extend(forecast_rows(held, persistence, fold, "latest_persistence"))
        for row in inner_rows:
            row["outer_fold"] = fold
            row["calibration_provenance"] = (
                "innerheld_patient_outcomes_also_used_for_hyperparameter_selection; exploratory_not_independent_calibration"
            )
        pd.DataFrame(inner_rows).to_csv(
            output / f"fold_{fold}_all_inner_oof.csv", index=False
        )
        chosen_inner = [
            r
            for r in inner_rows
            if r["model"] == chosen["family"]
            and r["artifact_key"] == chosen["key"]
            and r["clinical_penalty"] == chosen["clinical_penalty"]
        ]
        pd.DataFrame(chosen_inner).to_csv(
            output / f"fold_{fold}_selected_inner_oof.csv", index=False
        )
        return predictions


def performance(frame):
    output = {}
    frame = frame.copy()
    frame["error"] = frame.prediction_ml - frame.target_ml
    frame["absolute_error"] = frame.error.abs()
    frame["squared_error"] = frame.error**2
    z = 1.6448536269514722
    frame["covered90"] = frame.absolute_error <= z * frame.predictive_sd_ml
    frame["width90"] = 2 * z * frame.predictive_sd_ml
    lo, hi = (
        frame.prediction_ml - z * frame.predictive_sd_ml,
        frame.prediction_ml + z * frame.predictive_sd_ml,
    )
    frame["interval_score90"] = (
        hi
        - lo
        + 20 * (lo - frame.target_ml).clip(lower=0)
        + 20 * (frame.target_ml - hi).clip(lower=0)
    )
    for (model, updates), group in frame.groupby(["model", "updates"]):
        g = group.groupby("patient_id")
        output[f"{model}/updates_{updates}"] = {
            "patients": len(g),
            "visits": len(group),
            "mae_ml": float(g.absolute_error.mean().mean()),
            "rmse_ml": float(np.sqrt(g.squared_error.mean().mean())),
            "empirical_coverage90": float(g.covered90.mean().mean()),
            "mean_width90_ml": float(g.width90.mean().mean()),
            "interval_score90_ml": float(g.interval_score90.mean().mean()),
        }
    return output


def paired_comparisons(frame, seed):
    results = []
    rng = np.random.default_rng(seed)
    for updates in (0, 1, 2):
        subset = frame.loc[frame.updates == updates].copy()
        subset["ae"] = (subset.prediction_ml - subset.target_ml).abs()
        means = subset.groupby(["patient_id", "model"]).ae.mean().unstack()
        for model in means.columns:
            if model == "latest_persistence":
                continue
            difference = (means[model] - means.latest_persistence).dropna().to_numpy()
            sampled = rng.choice(
                difference, size=(4000, len(difference)), replace=True
            ).mean(1)
            results.append(
                {
                    "model": model,
                    "updates": updates,
                    "comparator": "latest_persistence",
                    "mae_difference_ml": float(difference.mean()),
                    "ci95_ml": np.quantile(sampled, [0.025, 0.975]).tolist(),
                    "patients": len(difference),
                    "negative_favors_model": True,
                    "uncertainty_limit": "Exploratory patient bootstrap conditional on overlapping CV training folds; model ranking already viewed in development",
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/clinical_monitoring_v3/models"
    )
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "locked_config.json").exists():
        raise FileExistsError(
            "Preserve prior outcomes: choose a fresh output directory"
        )
    source = ROOT / "results/osic_forecast_20261114/cohort.json"
    fold_file = ROOT / "results/encoder_benchmark/nested_development/folds.json"
    fold_data = json.loads(fold_file.read_text())
    cfg = {
        "seed": 20261116,
        "clinical_penalties": [0.1, 1, 10, 100],
        "specifications": specifications(),
        "inner_folds": 3,
        "outer_folds": 5,
        "selection_metric": "Equal-patient, equal-history 0/1/2-update MAE on common future targets; family and dynamics chosen entirely within outer training patients",
        "original_reference_alpha": "Inner static all-future clinical MAE, replicating previous reference",
        "future_lead_weeks": [4, 52],
        "common_future": "Target >= second new PFT+4wk and <= initial assessment+52wk",
        "source_cohort_sha256": sha(source),
        "outer_folds_sha256": sha(fold_file),
        "old_test_targets_used": False,
        "external_validation": False,
        "scope": "FVC in OSIC fibrosis development patients; no COPD FEV1 claim",
        "clinical_validation": False,
        "uncertainty": "Train-only plug-in Gaussian observation uncertainty; uncalibrated",
        "method_sources": [
            "https://gaussianprocess.org/gpml/chapters/",
            "https://users.aalto.fi/~ssarkka/pub/gp-ts-kfrts.pdf",
        ],
        "hardware_policy": "Five independent outer-fold CPU workers, one BLAS thread each; tiny matrices have no useful GPU workload",
    }
    save(args.output / "locked_config.json", cfg)
    
    source_data = json.loads(source.read_text())
    allowed = set(fold_data["patient_ids"])
    if any(source_data["patient_split"][patient] == "test" for patient in allowed):
        raise ValueError("Old viewed test patient entered development folds")
    records = sorted(
        [r for r in source_data["records"] if r["patient_id"] in allowed],
        key=lambda r: r["patient_id"],
    )
    if len(records) != 118 or len(allowed) != 118:
        raise ValueError("Expected the fixed 118-patient development cohort")
    tasks = []
    for fold, ids in sorted(fold_data["outer_validation"].items()):
        held_ids = set(ids)
        tasks.append(
            (
                int(fold),
                [r for r in records if r["patient_id"] not in held_ids],
                [r for r in records if r["patient_id"] in held_ids],
            )
        )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        all_rows = Parallel(n_jobs=args.workers)(
            delayed(outer_worker)(fold, train, held, cfg, args.output)
            for fold, train, held in tasks
        )
    frame = pd.DataFrame([row for rows in all_rows for row in rows])
    frame.to_csv(args.output / "oof_predictions.csv", index=False)
    common = frame.loc[frame.common_future_target]
    save(args.output / "common_future_performance.json", performance(common))
    save(args.output / "all_horizon_performance.json", performance(frame))
    save(
        args.output / "paired_vs_latest_persistence.json",
        paired_comparisons(common, cfg["seed"]),
    )
    selected, chosen, grid, inner_rows = inner_search(records, cfg, return_rows=True)
    artifact = fit_selected(records, chosen)
    artifact.update(
        scope=cfg["scope"],
        source_config_sha256=sha(args.output / "locked_config.json"),
        development_fit_only=True,
    )
    save(args.output / "development_selected_model.json", artifact)
    save(
        args.output / "development_selection.json",
        {"selected_by_family": selected, "selected_pipeline": chosen, "grid": grid},
    )
    pd.DataFrame(inner_rows).to_csv(
        args.output / "development_all_inner_oof.csv", index=False
    )
    for family, choice in selected.items():
        save(args.output / f"development_{family}.json", fit_selected(records, choice))
    save(
        args.output / "summary.json",
        {
            "status": "completed_nested_internal_development",
            "patients": len(records),
            "outer_folds": 5,
            "old_test_evaluated": False,
            "clinical_validation": False,
            "external_validation": False,
            "selected_deployment_family": chosen["family"],
            "selected_deployment_spec": chosen,
            "elapsed_seconds": time.monotonic() - start,
            "common_future_visits_per_model_history": int(
                common.groupby(["model", "updates"]).size().min()
            ),
            "common_future_performance": performance(common),
            "calibration_warning": "Inner selected-config residuals also informed hyperparameter selection; no independent conformal-calibration guarantee",
        },
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "output": str(args.output),
                "selected": chosen,
                "seconds": time.monotonic() - start,
            }
        )
    )


if __name__ == "__main__":
    main()
