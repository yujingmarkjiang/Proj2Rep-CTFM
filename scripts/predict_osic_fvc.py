#!/usr/bin/env python3
'Local saved-head FVC forecasts from baseline covariates and frozen CT features.'

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from train_osic_forecast import CLINICAL_NAMES, ROOT, clinical_vector

from lungct.forecast import SlopeHead, forecast_fvc

MODELS = (
    "selected",
    "persistence",
    "clinical_ridge",
    "ct_clinical_ridge",
    "ct_clinical_mlp",
)
BASELINE_KEYS = (
    "patient_id",
    "baseline_fvc_ml",
    "baseline_percent",
    "baseline_age",
    "baseline_week",
    "landmark_week",
    "baseline_sex",
    "baseline_smoking_status",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite_array(value, shape, label):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid {label}: expected finite shape {shape}")
    return result


def validate_record(record, weeks):
    if any(key not in record for key in BASELINE_KEYS):
        raise ValueError("Missing required baseline record fields")
    baseline = {key: record[key] for key in BASELINE_KEYS}
    if baseline["patient_id"] is None or not str(baseline["patient_id"]).strip():
        raise ValueError("Patient ID must be nonempty")
    baseline["patient_id"] = str(baseline["patient_id"])
    numeric = (
        "baseline_fvc_ml",
        "baseline_percent",
        "baseline_age",
        "baseline_week",
        "landmark_week",
    )
    for key in numeric:
        baseline[key] = float(baseline[key])
        if not np.isfinite(baseline[key]):
            raise ValueError("Baseline covariates must be finite")
    if (
        baseline["baseline_fvc_ml"] <= 0
        or baseline["baseline_percent"] <= 0
        or baseline["baseline_age"] <= 0
    ):
        raise ValueError("Baseline FVC, Percent and age must be positive")
    if (
        baseline["landmark_week"] < 0
        or baseline["baseline_week"] > baseline["landmark_week"]
    ):
        raise ValueError(
            "Require baseline_week <= landmark_week and landmark_week >= 0"
        )
    
    
    covariates = finite_array(
        clinical_vector(baseline), (len(CLINICAL_NAMES),), "clinical vector"
    )
    weeks = np.asarray(weeks, dtype=np.float64)
    if weeks.ndim != 1 or len(weeks) == 0 or not np.isfinite(weeks).all():
        raise ValueError("Forecast weeks must be a nonempty finite vector")
    if (weeks <= baseline["landmark_week"]).any():
        raise ValueError("Forecast weeks must be strictly after the landmark")
    return baseline, covariates, weeks


def load_preprocessing(path):
    with np.load(path, allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    clinical_mean = finite_array(values["clinical_mean"], (9,), "clinical mean")
    clinical_scale = finite_array(values["clinical_scale"], (9,), "clinical scale")
    ct_mean = finite_array(values["ct_mean"], (512,), "CT mean")
    ct_scale = finite_array(values["ct_scale"], (512,), "CT scale")
    pca_mean = finite_array(values["pca_mean"], (512,), "PCA mean")
    components = np.asarray(values["pca_components"], dtype=np.float64)
    if (
        components.ndim != 2
        or components.shape[1] != 512
        or components.shape[0] < 1
        or not np.isfinite(components).all()
    ):
        raise ValueError("Invalid PCA components")
    if (clinical_scale <= 0).any() or (ct_scale <= 0).any():
        raise ValueError("Standardization scales must be positive")
    return {
        "clinical_mean": clinical_mean,
        "clinical_scale": clinical_scale,
        "ct_mean": ct_mean,
        "ct_scale": ct_scale,
        "pca_mean": pca_mean,
        "pca_components": components,
    }


def read_features(record, required):
    if "features_path" not in record:
        if required:
            raise ValueError("The CT model requires features_path")
        return None, None
    path = Path(record["features_path"])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    digest = sha256(path)
    if "features_sha256" in record and digest != record["features_sha256"]:
        raise ValueError("Feature hash differs from the supplied expected hash")
    features = np.load(path, allow_pickle=False)
    if features.shape == (1, 512):
        features = features[0]
    features = finite_array(features, (512,), "CT features")
    return features, {
        "path": str(path),
        "sha256": digest,
        "expected_hash_checked": "features_sha256" in record,
    }


def predict_record(record, weeks, run_dir, model="selected"):
    """Reconstruct saved preprocessing/heads and forecast one patient's FVC."""
    if model not in MODELS:
        raise ValueError("Unknown saved-model choice")
    run_dir = Path(run_dir).resolve()
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    selected = summary["selected_model_by_validation"]
    selection_path = run_dir / "selection_locked_before_test.json"
    if selection_path.exists():
        locked = json.loads(selection_path.read_text())
        if locked["selected_model"] != selected:
            raise ValueError("Saved model selection differs from the locked selection")
    resolved = selected if model == "selected" else model
    if resolved not in MODELS[1:]:
        raise ValueError("Invalid selected model in run summary")
    config = summary["study_config"]
    if config.get("clinical_feature_names", CLINICAL_NAMES) != CLINICAL_NAMES:
        raise ValueError("Saved clinical feature order is incompatible")
    baseline, covariates, weeks = validate_record(record, weeks)
    features, feature_receipt = read_features(
        record, required=resolved.startswith("ct_")
    )
    preprocessing_path = run_dir / "preprocessing.npz"
    preprocessing = load_preprocessing(preprocessing_path)
    clinical_x = (covariates - preprocessing["clinical_mean"]) / preprocessing[
        "clinical_scale"
    ]
    fused_x = None
    if features is not None:
        ct_x = (features - preprocessing["ct_mean"]) / preprocessing["ct_scale"]
        ct_x = (ct_x - preprocessing["pca_mean"]) @ preprocessing["pca_components"].T
        fused_x = np.concatenate((clinical_x, ct_x))
    artifacts = {
        "summary_sha256": sha256(summary_path),
        "preprocessing_sha256": sha256(preprocessing_path),
    }
    if resolved == "persistence":
        slope = 0.0
    elif resolved in ("clinical_ridge", "ct_clinical_ridge"):
        ridge_path = run_dir / "ridge_heads.npz"
        with np.load(ridge_path, allow_pickle=False) as bundle:
            coefficient = bundle[resolved]
        inputs = clinical_x if resolved == "clinical_ridge" else fused_x
        coefficient = finite_array(
            coefficient, (len(inputs) + 1,), "ridge coefficients"
        )
        slope = float(np.append(inputs, 1.0) @ coefficient)
        artifacts["ridge_heads_sha256"] = sha256(ridge_path)
    else:
        checkpoint = run_dir / summary.get("checkpoint", "best_head.safetensors")
        if sha256(checkpoint) != summary["checkpoint_sha256"]:
            raise ValueError("Saved MLP checkpoint hash mismatch")
        state = load_file(checkpoint, device="cpu")
        if not all(torch.isfinite(value).all().item() for value in state.values()):
            raise ValueError("Nonfinite MLP weights")
        head = SlopeHead(len(fused_x), hidden=int(config["mlp_hidden"]))
        head.load_state_dict(state, strict=True)
        head.eval()
        with torch.inference_mode():
            slope = float(
                head(torch.tensor(fused_x[None], dtype=torch.float32))[0].item()
            )
        artifacts["checkpoint_sha256"] = sha256(checkpoint)
    if not np.isfinite(slope):
        raise ValueError("Nonfinite predicted slope")
    prediction = forecast_fvc(
        slope, baseline["baseline_fvc_ml"], baseline["baseline_week"], weeks
    )
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite forecast")
    return {
        "status": "research_only_prediction",
        "clinical_validation": False,
        "calibrated_uncertainty_available": False,
        "requested_model": model,
        "model": resolved,
        "selection_basis": "saved validation selection"
        if model == "selected"
        else "explicit model choice",
        "baseline": baseline,
        "annual_fvc_change_ml_per_year": slope * 1000.0,
        "predictions": [
            {
                "week": float(week),
                "forecast_lead_from_landmark_weeks": float(
                    week - baseline["landmark_week"]
                ),
                "elapsed_from_baseline_weeks": float(week - baseline["baseline_week"]),
                "predicted_fvc_ml": float(value),
            }
            for week, value in zip(weeks, prediction, strict=True)
        ],
        "provenance": {
            "run_dir": str(run_dir),
            "artifacts": artifacts,
            "features": feature_receipt,
            "preprocessing_fit": "saved training-patient parameters; no inference-time fitting",
            "input_fields": list(BASELINE_KEYS)
            + (["features_path"] if features is not None else []),
            "future_covariates_or_labels_used": False,
        },
        "scope": "Local fibrosis research-model inference; no diagnosis, treatment benefit, early-COPD validation or calibrated prediction interval.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--weeks", nargs="+", type=float, required=True)
    parser.add_argument("--model", choices=MODELS, default="selected")
    parser.add_argument(
        "--run-dir", type=Path, default=ROOT / "results/osic_forecast_20261114"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output exists; use a new path")
    try:
        record = json.loads(args.record_json.read_text())
        result = predict_record(record, args.weeks, args.run_dir, args.model)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))
    result["provenance"]["record_json_sha256"] = sha256(args.record_json)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
