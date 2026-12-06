#!/usr/bin/env python3
'Train the shared-study clinical FVC reference on its training partition.'

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.1, 1.0, 10.0, 100.0)
FEATURE_NAMES = (
    "baseline_fvc_litres",
    "baseline_percent_div100",
    "baseline_age_div100",
    "baseline_week_div52",
    "landmark_week_div52",
    "female",
    "ex_smoker",
    "currently_smokes",
    "never_smoked",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clinical(record):
    """Baseline allowlist matching the shared study's nine clinical variables."""
    sex, smoking = record["baseline_sex"], record["baseline_smoking_status"]
    if sex not in ("Male", "Female") or smoking not in (
        "Ex-smoker",
        "Currently smokes",
        "Never smoked",
    ):
        raise ValueError("Unsupported baseline sex or smoking category")
    values = np.asarray(
        [
            float(record["baseline_fvc_ml"]) / 1000,
            float(record["baseline_percent"]) / 100,
            float(record["baseline_age"]) / 100,
            float(record["baseline_week"]) / 52,
            float(record["landmark_week"]) / 52,
            float(sex == "Female"),
            float(smoking == "Ex-smoker"),
            float(smoking == "Currently smokes"),
            float(smoking == "Never smoked"),
        ],
        float,
    )
    if not np.isfinite(values).all() or (values[:3] <= 0).any():
        raise ValueError(
            "Clinical covariates must be finite; FVC, Percent and age positive"
        )
    if values[4] < 0 or values[3] > values[4]:
        raise ValueError("Baseline measurement must not follow the assessment landmark")
    return values


def _targets(record):
    baseline = float(record["baseline_fvc_ml"])
    baseline_week = float(record["baseline_week"])
    landmark = float(record["landmark_week"])
    rows = record["targets"]
    if not rows:
        raise ValueError("Each fitted/evaluated patient needs future FVC observations")
    weeks = np.asarray([row["week"] for row in rows], float)
    outcome = np.asarray([row["fvc_ml"] for row in rows], float)
    if (
        not np.isfinite(np.r_[weeks, outcome, baseline, baseline_week, landmark]).all()
        or (outcome <= 0).any()
        or (weeks <= landmark).any()
    ):
        raise ValueError(
            "Future target FVC must be finite, positive and strictly after assessment"
        )
    if len(np.unique(weeks)) != len(weeks):
        raise ValueError("Same-week target replicates must be collapsed before fitting")
    
    elapsed = (weeks - baseline_week) / 52
    for row, value in zip(rows, elapsed, strict=True):
        if "elapsed_years" in row and not np.isclose(
            float(row["elapsed_years"]), value, rtol=1e-10, atol=1e-10
        ):
            raise ValueError(
                "Stored target elapsed_years disagrees with actual PFT times"
            )
    return weeks, elapsed, outcome


def _validate_patients(records, expected_split):
    if not records:
        raise ValueError("Patient collection must not be empty")
    identifiers = [str(record["patient_id"]) for record in records]
    if any(not patient.strip() for patient in identifiers) or len(
        set(identifiers)
    ) != len(identifiers):
        raise ValueError("Patient IDs must be nonempty and unique")
    for record in records:
        if record.get("task", "fibrosis") != "fibrosis":
            raise ValueError("The FVC reference accepts fibrosis patients only")
        for field in ("split", "partition", "fold_role", "role"):
            if field in record and record[field] != expected_split:
                raise ValueError(f"Expected only {expected_split} patients")
        clinical(record)
        _targets(record)
    return identifiers


def load_manifest(path, split):
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation manifests are permitted here")
    records = []
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                if record.get("task") == "fibrosis":
                    records.append(record)
    _validate_patients(records, split)
    return records


def fit_coefficients(design, records, alpha):
    """Ridge on anchored FVC change with equal total weight for each patient."""
    design = np.asarray(design, float)
    alpha = float(alpha)
    if (
        design.ndim != 2
        or len(design) != len(records)
        or not np.isfinite(design).all()
        or not np.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("Need a finite patient design matrix and positive ridge alpha")
    information = np.zeros((design.shape[1], design.shape[1]))
    rhs = np.zeros(design.shape[1])
    for covariates, record in zip(design, records, strict=True):
        _, elapsed, outcome = _targets(record)
        change_litres = (outcome - record["baseline_fvc_ml"]) / 1000
        information += np.outer(covariates, covariates) * np.mean(elapsed**2)
        rhs += covariates * np.mean(elapsed * change_litres)
    penalized = information + alpha * np.eye(design.shape[1])
    coefficients = np.linalg.solve(penalized, rhs)
    effective_df = float(np.trace(np.linalg.solve(penalized, information)))
    return coefficients, effective_df


def evaluate_slopes(records, slopes):
    """Equal-patient MAE/RMSE and auditable actual-week prediction rows."""
    slopes = np.asarray(slopes, float)
    if slopes.shape != (len(records),) or not np.isfinite(slopes).all():
        raise ValueError("Need one finite litres/year slope per patient")
    patient_rows, prediction_rows = [], []
    for record, slope in zip(records, slopes, strict=True):
        weeks, elapsed, outcome = _targets(record)
        mean = record["baseline_fvc_ml"] + elapsed * 1000 * slope
        error = mean - outcome
        patient_rows.append(
            {
                "patient_id": str(record["patient_id"]),
                "slope_1000ml_per_year": float(slope),
                "slope_ml_per_year": float(1000 * slope),
                "target_count": len(weeks),
                "mae_ml": float(np.mean(np.abs(error))),
                "mse_ml2": float(np.mean(error**2)),
                "mean_error_ml": float(np.mean(error)),
            }
        )
        for week, dt, actual, predicted, residual in zip(
            weeks, elapsed, outcome, mean, error, strict=True
        ):
            prediction_rows.append(
                {
                    "patient_id": str(record["patient_id"]),
                    "target_week": float(week),
                    "baseline_week": float(record["baseline_week"]),
                    "elapsed_years": float(dt),
                    "observed_fvc_ml": float(actual),
                    "prediction_ml": float(predicted),
                    "error_ml": float(residual),
                    "slope_1000ml_per_year": float(slope),
                }
            )
    return (
        {
            "patient_weighted_mae_ml": float(
                np.mean([row["mae_ml"] for row in patient_rows])
            ),
            "patient_weighted_rmse_ml": float(
                np.sqrt(np.mean([row["mse_ml2"] for row in patient_rows]))
            ),
            "patients": len(records),
            "future_observations": len(prediction_rows),
        },
        patient_rows,
        prediction_rows,
    )


def fit_baseline(train, validation, alphas=ALPHAS):
    """Fit training-only scalers/heads, selecting alpha on validation patients."""
    train_ids = _validate_patients(train, "train")
    validation_ids = _validate_patients(validation, "validation")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Training and validation patients must be disjoint")
    alphas = [float(value) for value in alphas]
    if (
        not alphas
        or len(set(alphas)) != len(alphas)
        or not np.isfinite(alphas).all()
        or min(alphas) <= 0
    ):
        raise ValueError(
            "Candidate ridge strengths must be unique, finite and positive"
        )
    scaler = StandardScaler().fit(np.asarray([clinical(record) for record in train]))
    train_design = np.column_stack(
        [
            scaler.transform(np.asarray([clinical(record) for record in train])),
            np.ones(len(train)),
        ]
    )
    validation_design = np.column_stack(
        [
            scaler.transform(np.asarray([clinical(record) for record in validation])),
            np.ones(len(validation)),
        ]
    )
    candidates = []
    with threadpool_limits(limits=1):
        for alpha in alphas:
            coefficients, effective_df = fit_coefficients(train_design, train, alpha)
            metrics, _, _ = evaluate_slopes(
                validation, validation_design @ coefficients
            )
            candidates.append(
                {
                    "alpha": alpha,
                    "metrics": metrics,
                    "coefficients": coefficients,
                    "effective_df": effective_df,
                }
            )
    selected = min(
        candidates,
        key=lambda row: (row["metrics"]["patient_weighted_mae_ml"], row["alpha"]),
    )
    train_metrics, train_patients, _ = evaluate_slopes(
        train, train_design @ selected["coefficients"]
    )
    validation_metrics, validation_patients, predictions = evaluate_slopes(
        validation, validation_design @ selected["coefficients"]
    )
    persistence_metrics, persistence_patients, persistence_predictions = (
        evaluate_slopes(validation, np.zeros(len(validation)))
    )
    residual_mean = float(np.mean([row["mean_error_ml"] for row in train_patients]))
    residual_variance = max(
        0.0,
        float(np.mean([row["mse_ml2"] for row in train_patients])) - residual_mean**2,
    )
    effective_df = selected["effective_df"]
    corrected_variance = (
        residual_variance * len(train) / max(1e-12, len(train) - effective_df)
    )
    train_residual_sd = max(25.0, float(np.sqrt(corrected_variance)))
    model = {
        "format_version": 1,
        "model": "baseline_clinical_anchored_fvc_ridge",
        "feature_names": list(FEATURE_NAMES),
        "constant_column": "last; penalized identically to clinical columns",
        "output_units": "1000_mL_per_year",
        "forecast_equation": "baseline_fvc_ml + 1000 * slope * (target_week-baseline_week)/52",
        "clinical_mean": scaler.mean_.tolist(),
        "clinical_scale": scaler.scale_.tolist(),
        "coefficients": selected["coefficients"].tolist(),
        "selected_alpha": selected["alpha"],
        "candidate_alphas": alphas,
        "selection_metric": "validation_equal_patient_MAE_mL",
        "objective": "sum over patients of mean over their future targets of squared FVC change error in litres; plus alpha times squared coefficient norm",
        "training_patient_ids": train_ids,
        "validation_selection_patient_ids": validation_ids,
        "scaler_fit_patients": len(train),
        "coefficient_fit_patients": len(train),
        "training_effective_degrees_of_freedom": effective_df,
        "train_residual_sd_ml": train_residual_sd,
        "train_residual_mean_error_ml": residual_mean,
        "train_residual_sd_method": "Equal-patient centered training residual variance, effective-DF correction n_patients/(n_patients-df), floor 25 mL SD; plug-in research scale, not isolated measurement noise or a clinical calibration guarantee.",
        "intervals_or_risk_calibrated": False,
        "validation_used_for_coefficients_or_scaler": False,
        "inference_uses_targets": False,
        "scope": "Shared-study clinical reference fitted only to fibrosis training patients; validation selects alpha. No COPD, external clinical validation or treatment claim.",
    }
    metrics = {
        "selected_alpha": selected["alpha"],
        "validation_clinical": validation_metrics,
        "validation_persistence": persistence_metrics,
        "training_clinical": train_metrics,
        "train_residual_sd_ml": train_residual_sd,
        "candidate_validation_metrics": [
            {"alpha": row["alpha"], **row["metrics"]} for row in candidates
        ],
    }
    for row, persistence in zip(validation_patients, persistence_patients, strict=True):
        row["persistence_mae_ml"] = persistence["mae_ml"]
    for row, persistence in zip(predictions, persistence_predictions, strict=True):
        row["persistence_prediction_ml"] = persistence["prediction_ml"]
        row["persistence_error_ml"] = persistence["error_ml"]
    return model, metrics, validation_patients, predictions


def predict_slopes(records, checkpoint_dir):
    'Load saved training transformations; return slopes in 1000 mL/year.'
    path = Path(checkpoint_dir)
    with np.load(path / "model.npz", allow_pickle=False) as bundle:
        mean = np.asarray(bundle["clinical_mean"], float)
        scale = np.asarray(bundle["clinical_scale"], float)
        coefficients = np.asarray(bundle["coefficients"], float)
    if (
        mean.shape != (9,)
        or scale.shape != (9,)
        or coefficients.shape != (10,)
        or not np.isfinite(np.r_[mean, scale, coefficients]).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid saved clinical FVC reference transformations")
    if not records:
        return np.empty(0, dtype=float)
    values = np.asarray([clinical(record) for record in records])
    slopes = (
        np.column_stack([(values - mean) / scale, np.ones(len(records))]) @ coefficients
    )
    if not np.isfinite(slopes).all():
        raise ValueError("Clinical baseline produced nonfinite slopes")
    return slopes


def _save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_fit(
    model, metrics, patients, predictions, checkpoint_dir, result_dir, provenance=None
):
    checkpoint_dir, result_dir = Path(checkpoint_dir), Path(result_dir)
    for directory in (checkpoint_dir, result_dir):
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"Output directory is not empty: {directory}")
    for directory in (checkpoint_dir, result_dir):
        directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        checkpoint_dir / "model.npz",
        clinical_mean=np.asarray(model["clinical_mean"]),
        clinical_scale=np.asarray(model["clinical_scale"]),
        coefficients=np.asarray(model["coefficients"]),
    )
    config = {**model, "provenance": {} if provenance is None else provenance}
    _save_json(checkpoint_dir / "config.json", config)
    _save_json(result_dir / "metrics.json", metrics)
    _save_csv(result_dir / "validation_slopes_and_patient_metrics.csv", patients)
    _save_csv(result_dir / "validation_predictions.csv", predictions)
    _save_json(
        result_dir / "audit.json",
        {
            "training_patients": len(model["training_patient_ids"]),
            "validation_selection_patients": len(
                model["validation_selection_patient_ids"]
            ),
            "training_validation_patient_overlap": [],
            "only_manifest_splits_opened": ["train", "validation"],
            "calibration_stress_or_old_test_opened": False,
            "training_only_scaler_and_coefficients": True,
            "shared_study_fit_cohort_used": True,
            "existing_118_patient_reference_reused": False,
            "checkpoint_model_sha256": sha256(checkpoint_dir / "model.npz"),
            "checkpoint_config_sha256": sha256(checkpoint_dir / "config.json"),
            "provenance": {} if provenance is None else provenance,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=ROOT / "data/processed/shared_lung_v1/train.jsonl",
    )
    parser.add_argument(
        "--validation-jsonl",
        type=Path,
        default=ROOT / "data/processed/shared_lung_v1/validation.jsonl",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints/shared_lung_v1/fvc_baseline",
    )
    parser.add_argument(
        "--result-dir", type=Path, default=ROOT / "results/shared_lung_v1/fvc_baseline"
    )
    args = parser.parse_args()
    try:
        train = load_manifest(args.train_jsonl, "train")
        validation = load_manifest(args.validation_jsonl, "validation")
        if len(train) != 65 or len(validation) != 29:
            raise ValueError(
                f"Expected shared-study 65 training and 29 validation fibrosis patients; got {len(train)} and {len(validation)}"
            )
        model, metrics, patients, predictions = fit_baseline(train, validation)
        save_fit(
            model,
            metrics,
            patients,
            predictions,
            args.checkpoint_dir,
            args.result_dir,
            provenance={
                "training_manifest": str(args.train_jsonl.resolve()),
                "training_manifest_sha256": sha256(args.train_jsonl),
                "validation_manifest": str(args.validation_jsonl.resolve()),
                "validation_manifest_sha256": sha256(args.validation_jsonl),
                "source_script_sha256": sha256(Path(__file__)),
            },
        )
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
