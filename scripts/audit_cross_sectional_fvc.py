#!/usr/bin/env python3
"""Post hoc baseline-FVC diagnostic; never a rescue of future-FVC forecasting."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from benchmark_encoders import ROOT, folds, load_banks, paired_interval, save, sha
from joblib import Parallel, delayed, parallel_config
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PREDICTOR_FIELDS = (
    "baseline_age",
    "baseline_sex",
    "baseline_smoking_status",
    "baseline_week",
    "landmark_week",
)
FEATURE_NAMES = (
    "age_centuries",
    "female",
    "ex_smoker",
    "current_smoker",
    "never_smoked",
    "baseline_week_years",
    "ct_lag_at_landmark_years",
)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def clinical_without_fvc(record):
    """Strict whitelist: FVC, FVC-derived Percent and repeated PFTs are absent."""
    sex, smoking = record["baseline_sex"], record["baseline_smoking_status"]
    if sex not in ("Male", "Female") or smoking not in (
        "Ex-smoker",
        "Currently smokes",
        "Never smoked",
    ):
        raise ValueError("Unexpected clinical demographic category")
    values = np.asarray(
        [
            float(record["baseline_age"]) / 100,
            float(sex == "Female"),
            float(smoking == "Ex-smoker"),
            float(smoking == "Currently smokes"),
            float(smoking == "Never smoked"),
            float(record["baseline_week"]) / 52,
            float(record["landmark_week"]) / 52,
        ],
        np.float64,
    )
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite allowed clinical covariate")
    return values


def checked_outer_folds(ids, stored, old_test_ids):
    if len(set(ids)) != len(ids) or set(ids) & set(old_test_ids):
        raise ValueError("Duplicate patients or old-test overlap")
    if stored["patient_ids"] != ids:
        raise ValueError("Development ordering differs from the saved benchmark folds")
    index = {patient: i for i, patient in enumerate(ids)}
    seen, result = set(), []
    for label, patients in sorted(
        stored["outer_validation"].items(), key=lambda x: int(x[0])
    ):
        if (
            len(set(patients)) != len(patients)
            or seen & set(patients)
            or not set(patients).issubset(index)
        ):
            raise ValueError("Invalid or overlapping outer held-out patients")
        seen.update(patients)
        held = np.asarray([index[patient] for patient in patients], int)
        train = np.asarray(sorted(set(range(len(ids))) - set(held)), int)
        if not len(held) or not len(train):
            raise ValueError("Empty training/held partition")
        result.append((int(label), train, held))
    if seen != set(ids):
        raise ValueError(
            "Outer folds do not cover every development patient exactly once"
        )
    return result


def transform_fold(clinical, images, train, held, seed):
    """Fit all scales and PCA solely on this fold's training patients."""
    cscale = StandardScaler().fit(clinical[train])
    fit, predict = cscale.transform(clinical[train]), cscale.transform(clinical[held])
    image_scale = pca = None
    if images is not None:
        image_scale = StandardScaler().fit(images[train])
        pca = PCA(
            n_components=min(16, len(train) - 1, images.shape[1]),
            whiten=True,
            svd_solver="randomized",
            random_state=seed,
        )
        zfit = pca.fit_transform(image_scale.transform(images[train]))
        zpredict = pca.transform(image_scale.transform(images[held]))
        fit, predict = (
            np.column_stack([fit, zfit]),
            np.column_stack([predict, zpredict]),
        )
    if not np.isfinite(fit).all() or not np.isfinite(predict).all():
        raise ValueError("Nonfinite training-only standardized/PCA features")
    return (
        fit,
        predict,
        {"clinical_scaler": cscale, "image_scaler": image_scale, "pca": pca},
    )


def worker(name, images, clinical, target_liters, ids, train, held, config, fold):
    with threadpool_limits(limits=2):
        inner = folds(train, ids, config["inner_folds"], config["seed"] + 41)
        scores = {alpha: [] for alpha in ALPHAS}
        for validation in inner:
            fit = np.asarray(sorted(set(train) - set(validation)), int)
            xfit, xnew, _ = transform_fold(
                clinical, images, fit, validation, config["seed"]
            )
            for alpha in ALPHAS:
                model = Ridge(alpha=alpha).fit(xfit, target_liters[fit])
                errors = np.abs(model.predict(xnew) - target_liters[validation]) * 1000
                scores[alpha].extend(errors.tolist())
        best = min(ALPHAS, key=lambda alpha: (np.mean(scores[alpha]), -alpha))
        xfit, xnew, _ = transform_fold(clinical, images, train, held, config["seed"])
        model = Ridge(alpha=best).fit(xfit, target_liters[train])
        prediction = model.predict(xnew) * 1000
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite baseline-FVC predictions")
        return {
            "candidate": name,
            "outer_fold": fold,
            "selected_alpha": best,
            "inner_mae_ml": float(np.mean(scores[best])),
            "held_indices": held.tolist(),
            "predictions_ml": prediction.tolist(),
            "preprocessing_fit_patient_ids": [ids[i] for i in train],
            "feature_dimensions_before_pca": 0 if images is None else images.shape[1],
            "inner_grid": [
                {"alpha": alpha, "mae_ml": float(np.mean(errors))}
                for alpha, errors in scores.items()
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/encoder_benchmark/cross_sectional_fvc",
    )
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32:
        parser.error("jobs must be between1and32")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / "configs/encoder_benchmark_v2.json"
    source_path = ROOT / "results/osic_forecast_20261114/cohort.json"
    folds_path = ROOT / "results/encoder_benchmark/nested_development/folds.json"
    cfg, cohort, stored = [
        json.loads(path.read_text()) for path in (config_path, source_path, folds_path)
    ]
    records = sorted(
        [
            record
            for record in cohort["records"]
            if cohort["patient_split"][record["patient_id"]] != "test"
        ],
        key=lambda r: r["patient_id"],
    )
    ids = [record["patient_id"] for record in records]
    old_test_ids = {
        patient for patient, split in cohort["patient_split"].items() if split == "test"
    }
    partitions = checked_outer_folds(ids, stored, old_test_ids)
    if len(ids) != 118 or len(partitions) != 5:
        raise ValueError("Unexpected original development-fold inventory")
    clinical = np.stack([clinical_without_fvc(record) for record in records])
    target_liters = np.asarray(
        [float(record["baseline_fvc_ml"]) / 1000 for record in records]
    )
    if not np.isfinite(target_liters).all() or (target_liters <= 0).any():
        raise ValueError("Invalid baseline-FVC target")
    all_banks, receipts = load_banks(cfg, ids)
    names = ["clinical"]
    for name in cfg["encoders"]:
        variant = (
            "global"
            if name == "ctfm_64"
            else ("dual_embedding" if name == "radfinder" else "regional")
        )
        names.append(name + "/" + variant)
    banks = {name: all_banks[name] for name in names}
    preserved = [
        ROOT / "results/encoder_benchmark/nested_development" / name
        for name in (
            "summary.json",
            "selected_development_model.json",
            "selected_development_model.npz",
            "common_future_metrics.json",
        )
    ]
    before = {str(path.relative_to(ROOT)): sha(path) for path in preserved}
    locked = {
        "analysis": "EXPLORATORY_POSTHOC_CROSS_SECTIONAL_DIAGNOSTIC",
        "target": "baseline_fvc_ml/1000 liters",
        "predictor_fields": list(PREDICTOR_FIELDS),
        "clinical_feature_names": list(FEATURE_NAMES),
        "forbidden_predictors": [
            "baseline_fvc_ml",
            "baseline_percent",
            "targets",
            "all repeated or future PFT values",
        ],
        "conditions": "Clinical demographics/timing versus same covariates plus each frozen default bank",
        "alphas": list(ALPHAS),
        "pca_components": 16,
        "pca_whiten": True,
        "fit_intercept": True,
        "outer_folds": 5,
        "inner_folds": 3,
        "seed": cfg["seed"],
        "development_patients": len(ids),
        "old_test_evaluated": False,
        "future_FVC_values_read_as_predictors_or_targets": False,
        "source_cohort_sha256": sha(source_path),
        "source_config_sha256": sha(config_path),
        "source_fold_sha256": sha(folds_path),
        "script_sha256": sha(__file__),
        "feature_receipts": receipts,
        "interpretation": "Current function association only; cannot rescue the negative future-FVC endpoint or establish disease-specific severity; height/body-volume confounding unmeasured",
    }
    save(output / "locked_config.json", locked)
    temporary = output / "joblib_tmp"
    started = time.monotonic()
    with parallel_config(
        backend="loky", inner_max_num_threads=2, temp_folder=str(temporary)
    ):
        results = Parallel(n_jobs=min(args.jobs, len(banks) * len(partitions)))(
            delayed(worker)(
                name, images, clinical, target_liters, ids, train, held, cfg, fold
            )
            for fold, train, held in partitions
            for name, images in banks.items()
        )
    if temporary.exists() and not any(temporary.iterdir()):
        temporary.rmdir()
    save(output / "fold_results.json", results)
    predictions = {name: np.full(len(ids), np.nan) for name in banks}
    rows = []
    for result in results:
        name = result["candidate"]
        for i, prediction in zip(
            result["held_indices"], result["predictions_ml"], strict=True
        ):
            if np.isfinite(predictions[name][i]):
                raise ValueError("Duplicate out-of-fold prediction")
            predictions[name][i] = prediction
            rows.append(
                {
                    "candidate": name,
                    "outer_fold": result["outer_fold"],
                    "patient_id": ids[i],
                    "observed_baseline_fvc_ml": target_liters[i] * 1000,
                    "prediction_ml": prediction,
                    "absolute_error_ml": abs(prediction - target_liters[i] * 1000),
                }
            )
    if not all(np.isfinite(value).all() for value in predictions.values()):
        raise ValueError("Missing/nonfinite out-of-fold predictions")
    target_ml = target_liters * 1000
    clinical_errors = np.abs(predictions["clinical"] - target_ml)
    metrics = {}
    for name, prediction in predictions.items():
        error = prediction - target_ml
        result = {
            "patients": len(ids),
            "mae_ml": float(np.abs(error).mean()),
            "rmse_ml": float(np.sqrt(np.mean(error**2))),
            "r_squared": float(
                1 - np.sum(error**2) / np.sum((target_ml - target_ml.mean()) ** 2)
            ),
        }
        if name != "clinical":
            result["paired_difference_vs_clinical"] = paired_interval(
                np.abs(error), clinical_errors, cfg["bootstrap_resamples"], cfg["seed"]
            )
            result["paired_difference_vs_clinical"]["scope"] = (
                "Posthoc patient bootstrap conditional on completed fits; not multiplicity-adjusted or confirmatory"
            )
        metrics[name] = result
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    after = {str(path.relative_to(ROOT)): sha(path) for path in preserved}
    if before != after:
        raise ValueError("Primary future-FVC artifacts changed during diagnostic")
    summary = {
        "status": "completed_exploratory_posthoc_diagnostic",
        "development_patients": len(ids),
        "outer_folds": 5,
        "inner_folds": 3,
        "conditions": len(banks),
        "metrics": metrics,
        "elapsed_seconds": time.monotonic() - started,
        "old_test_evaluated": False,
        "baseline_fvc_and_percent_excluded_from_predictors": True,
        "future_pft_values_used": False,
        "primary_future_endpoint_artifacts_unchanged": True,
        "primary_future_endpoint_artifact_hashes": before,
        "interpretation": locked["interpretation"],
        "configuration": "locked_config.json",
        "scope": "Posthoc internal development associations; no external validation or rescue of primary forecasting result",
    }
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
