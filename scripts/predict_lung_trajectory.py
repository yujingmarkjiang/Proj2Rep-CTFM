#!/usr/bin/env python3
'Use a saved frozen-encoder slope prior with time-correct observed PFT updates.'

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from predict_osic_fvc import BASELINE_KEYS, finite_array, sha256
from train_osic_forecast import ROOT, clinical_vector

from lungct.trajectory import TrajectoryState


def baseline_inputs(record):
    if any(key not in record for key in BASELINE_KEYS):
        raise ValueError("Missing baseline record fields")
    baseline = {key: record[key] for key in BASELINE_KEYS}
    if baseline["patient_id"] is None or not str(baseline["patient_id"]).strip():
        raise ValueError("Patient ID must be nonempty")
    baseline["patient_id"] = str(baseline["patient_id"])
    for key in (
        "baseline_fvc_ml",
        "baseline_percent",
        "baseline_age",
        "baseline_week",
        "landmark_week",
    ):
        baseline[key] = float(baseline[key])
        if not np.isfinite(baseline[key]):
            raise ValueError("Baseline covariates must be finite")
    if (
        min(
            baseline["baseline_fvc_ml"],
            baseline["baseline_percent"],
            baseline["baseline_age"],
        )
        <= 0
    ):
        raise ValueError("Baseline FVC, Percent and age must be positive")
    if (
        baseline["landmark_week"] < 0
        or baseline["baseline_week"] > baseline["landmark_week"]
    ):
        raise ValueError("Invalid baseline/CT landmark ordering")
    return baseline, finite_array(
        clinical_vector(baseline), (9,), "baseline clinical vector"
    )


def load_slope_prior(record, run_dir):
    """Replay final development-only preprocessing and penalized slope head."""
    run_dir = Path(run_dir).resolve()
    selection_path = run_dir / "selected_development_model.json"
    checkpoint = run_dir / "selected_development_model.npz"
    config_path = run_dir / "locked_config.json"
    selection = json.loads(selection_path.read_text())
    config = json.loads(config_path.read_text())
    candidate = selection["candidate"]
    baseline, clinical = baseline_inputs(record)
    with np.load(checkpoint, allow_pickle=False) as bundle:
        values = {key: bundle[key] for key in bundle.files}
    clinical_mean = finite_array(values["clinical_mean"], (9,), "clinical mean")
    clinical_scale = finite_array(values["clinical_scale"], (9,), "clinical scale")
    if (clinical_scale <= 0).any():
        raise ValueError("Clinical standardization scales must be positive")
    design = np.concatenate(((clinical - clinical_mean) / clinical_scale, [1.0]))
    feature_receipt = None
    if candidate != "clinical":
        if record.get("feature_bank") != candidate:
            raise ValueError(
                "Input feature_bank must exactly match the selected encoder/variant"
            )
        if "features_path" not in record:
            raise ValueError("The selected image model requires features_path")
        path = Path(record["features_path"])
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
        digest = sha256(path)
        if "features_sha256" in record and digest != record["features_sha256"]:
            raise ValueError("Supplied image-feature SHA-256 does not match")
        features = np.load(path, allow_pickle=False)
        if features.ndim == 2 and features.shape[0] == 1:
            features = features[0]
        dimensions = int(selection["dimensions"])
        features = finite_array(features, (dimensions,), "selected image features")
        mean = finite_array(values["image_mean"], (dimensions,), "image mean")
        scale = finite_array(values["image_scale"], (dimensions,), "image scale")
        pca_mean = finite_array(values["pca_mean"], (dimensions,), "PCA mean")
        components = np.asarray(values["pca_components"], dtype=np.float64)
        if (
            components.ndim != 2
            or components.shape[1] != dimensions
            or not np.isfinite(components).all()
        ):
            raise ValueError("Invalid PCA component matrix")
        if (scale <= 0).any():
            raise ValueError("Image standardization scales must be positive")
        image = ((features - mean) / scale - pca_mean) @ components.T
        whiten = bool(config.get("pca_whiten", True))
        if whiten:
            variance = finite_array(
                values["pca_variance"], (len(components),), "PCA variance"
            )
            if (variance <= 0).any():
                raise ValueError("Whitened PCA variance must be positive")
            image /= np.sqrt(variance)
        clinical_penalty = float(selection["clinical_penalty"])
        image_penalty = float(selection["image_penalty"])
        if (
            not np.isfinite([clinical_penalty, image_penalty]).all()
            or min(clinical_penalty, image_penalty) <= 0
        ):
            raise ValueError(
                "Saved clinical/image penalties must be positive and finite"
            )
        
        design = np.concatenate(
            (design, image * np.sqrt(clinical_penalty / image_penalty))
        )
        feature_receipt = {
            "feature_bank": candidate,
            "path": str(path),
            "sha256": digest,
            "expected_hash_checked": "features_sha256" in record,
            "dimensions": dimensions,
            "pca_whiten": whiten,
        }
    coefficient = finite_array(
        values["coefficients"], design.shape, "slope coefficients"
    )
    slope = float(design @ coefficient) * 1000.0
    if not np.isfinite(slope):
        raise ValueError("Saved prior produced a nonfinite slope")
    return {
        "baseline": baseline,
        "slope_ml_per_year": slope,
        "candidate": candidate,
        "features": feature_receipt,
        "artifact_hashes": {
            "selected_model_json": sha256(selection_path),
            "selected_model_npz": sha256(checkpoint),
            "locked_config": sha256(config_path),
        },
        "selection_scope": selection.get("scope", "internal development model"),
    }


def known_updates(updates, baseline_week, as_of_week):
    """Read only values observed by the explicit prediction landmark."""
    known, ignored = [], 0
    for index, update in enumerate(updates):
        week = float(update["week"])
        if not np.isfinite(week):
            raise ValueError("PFT update weeks must be finite")
        if week > as_of_week:
            ignored += 1
            continue  
        if week <= baseline_week:
            raise ValueError("PFT updates must follow the initial baseline measurement")
        fvc = float(update["fvc_ml"])
        if not np.isfinite(fvc) or fvc <= 0:
            raise ValueError("Known PFT updates need finite positive FVC")
        known.append({"week": week, "fvc_ml": fvc, "input_index": index})
    return sorted(known, key=lambda row: (row["week"], row["input_index"])), ignored


def predict_trajectory(
    record, weeks, run_dir, as_of_week=None, updates=None, interval_level=0.90
):
    'Forecast from an explicit as-of time without assimilating future data.'
    run_dir = Path(run_dir).resolve()
    prior = load_slope_prior(record, run_dir)
    baseline = prior["baseline"]
    if as_of_week is None:
        as_of_week = record.get("forecast_as_of_week", baseline["landmark_week"])
    as_of_week = float(as_of_week)
    if not np.isfinite(as_of_week) or as_of_week < baseline["landmark_week"]:
        raise ValueError(
            "Forecast as-of week must be finite and not before the initial landmark"
        )
    weeks = np.asarray(weeks, dtype=np.float64)
    if (
        weeks.ndim != 1
        or not len(weeks)
        or not np.isfinite(weeks).all()
        or (weeks < as_of_week).any()
    ):
        raise ValueError("Forecast weeks must be finite and at/after the as-of week")
    if updates is None:
        updates = record.get("updates", [])
    observations, ignored = known_updates(
        updates, baseline["baseline_week"], as_of_week
    )
    noise_path = run_dir / "final_training_noise.json"
    noise_receipt = json.loads(noise_path.read_text())
    noise = noise_receipt.get("noise", noise_receipt)
    process_noise = noise.get("process_noise", noise.get("state_process_noise", 0.0))
    options = {
        "baseline_week": baseline["baseline_week"],
        "baseline_fvc_ml": baseline["baseline_fvc_ml"],
        "prior_slope_ml_per_year": prior["slope_ml_per_year"],
        "measurement_sd_ml": float(noise["measurement_sd_ml"]),
        "slope_sd_ml_per_year": float(noise["slope_sd_ml_per_year"]),
        "process_noise": float(process_noise),
    }
    initial = TrajectoryState(**options)
    original = initial.advance_to(as_of_week).forecast(
        weeks, interval_level=interval_level
    )
    state = TrajectoryState(**options)
    history = [
        {
            "kind": "initial_baseline",
            "week": baseline["baseline_week"],
            "fvc_ml": baseline["baseline_fvc_ml"],
        }
    ]
    for update in observations:
        state.observe(update["week"], update["fvc_ml"])
        history.append(
            {
                "kind": "observed_pft_update",
                "week": update["week"],
                "fvc_ml": update["fvc_ml"],
                "posterior_state_fvc_ml": float(state.mean[0]),
                "posterior_slope_ml_per_year": float(state.mean[1]),
            }
        )
    state.advance_to(as_of_week)
    before_mean, before_covariance = state.mean, state.covariance
    result = state.forecast(weeks, interval_level=interval_level)
    if not np.array_equal(before_mean, state.mean) or not np.array_equal(
        before_covariance, state.covariance
    ):
        raise RuntimeError("Forecasting unexpectedly mutated the posterior state")
    predictions = [
        {
            "week": float(week),
            "forecast_lead_weeks": float(week - as_of_week),
            "mean_fvc_ml": float(mean),
            "observation_sd_ml": float(std),
            "model_based_lower_fvc_ml": float(low),
            "model_based_upper_fvc_ml": float(high),
        }
        for week, mean, std, low, high in zip(
            weeks,
            result["mean"],
            result["std"],
            result["lo"],
            result["hi"],
            strict=True,
        )
    ]
    prior_predictions = [
        {
            "week": float(week),
            "mean_fvc_ml": float(mean),
            "model_based_lower_fvc_ml": float(low),
            "model_based_upper_fvc_ml": float(high),
        }
        for week, mean, low, high in zip(
            weeks, original["mean"], original["lo"], original["hi"], strict=True
        )
    ]
    noise_ids = noise.get(
        "training_patient_ids", noise_receipt.get("training_patient_ids", [])
    )
    ids_sha = hashlib.sha256(
        json.dumps(sorted(str(value) for value in noise_ids)).encode()
    ).hexdigest()
    return {
        "status": "research_only_trajectory_forecast",
        "clinical_validation": False,
        "candidate": prior["candidate"],
        "baseline": baseline,
        "as_of_week": as_of_week,
        "history": history,
        "known_pft_updates_used": len(observations),
        "future_pft_updates_ignored": ignored,
        "prior": {
            "slope_ml_per_year": prior["slope_ml_per_year"],
            "predictions_without_pft_updates": prior_predictions,
        },
        "posterior": {
            "state_week": state.week,
            "fvc_ml": float(state.mean[0]),
            "slope_ml_per_year": float(state.mean[1]),
            "covariance": state.covariance.tolist(),
        },
        "predictions": predictions,
        "intervals": {
            "level": float(interval_level),
            "type": "linear_Gaussian_model_based_observation_interval",
            "clinically_calibrated": False,
            "parameter_estimation_uncertainty_included": False,
            "measurement_sd_ml": options["measurement_sd_ml"],
            "slope_sd_ml_per_year": options["slope_sd_ml_per_year"],
            "process_noise": options["process_noise"],
        },
        "provenance": {
            "run_dir": str(run_dir),
            "artifacts": {**prior["artifact_hashes"], "noise_json": sha256(noise_path)},
            "features": prior["features"],
            "noise_training_patient_count": len(noise_ids),
            "noise_training_patient_ids_sha256": ids_sha,
            "noise_training_scope": noise_receipt.get(
                "scope", noise.get("training_only_scope", "development-only fit")
            ),
            "no_inference_time_fitting": True,
            "future_covariates_or_targets_used": False,
            "selection_scope": prior["selection_scope"],
        },
        "scope": "Development research prototype with time-correct PFT updates; no external clinical validation, diagnosis, treatment recommendation or verified individual digital twin.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--weeks", nargs="+", type=float, required=True)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "results/encoder_benchmark/nested_development",
    )
    parser.add_argument("--as-of-week", type=float)
    parser.add_argument("--interval-level", type=float, default=0.90)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output exists; use a new output path")
    try:
        record = json.loads(args.record_json.read_text())
        result = predict_trajectory(
            record,
            args.weeks,
            args.run_dir,
            args.as_of_week,
            interval_level=args.interval_level,
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    result["provenance"]["record_json_sha256"] = sha256(args.record_json)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
