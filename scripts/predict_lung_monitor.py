#!/usr/bin/env python3
"""Static and measurement-updated research FVC forecasts at explicit times."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from predict_lung_research import (
    bound_text_manifest,
    read_feature_vectors,
    support_report,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.expanded_inputs import is_comet
from lungct.flexible_trajectory_v3 import safe_record
from lungct.multi_encoder_fusion import clinical_features
from lungct.prediction_support import forecast_changes
from lungct.regularized_fusion import RegularizedFusionPredictor
from lungct.sequential_monitor import TrajectoryMonitor
from lungct.stacked_forecast import StackedForecastPredictor
from lungct.two_scale_forecast import TwoScaleForecaster


def load_forecaster(directory):
    cfg = json.loads((Path(directory) / "model_config.json").read_text())
    kind = cfg.get("model_type")
    if kind == "training_cv_frozen_feature_kernel_ridge_v1":
        return RegularizedFusionPredictor.load(directory), kind, cfg
    if kind == "patient_cross_fitted_convex_stack_v1":
        return StackedForecastPredictor.load(directory), kind, cfg
    if kind == "baseline_anchored_two_scale_forecast_v1":
        return TwoScaleForecaster.load(directory), kind, cfg
    raise ValueError("Unsupported baseline FVC forecaster")


def required_banks(model):
    if isinstance(model, RegularizedFusionPredictor):
        return list(model.candidate["banks"])
    if isinstance(model, StackedForecastPredictor):
        return list(
            dict.fromkeys(
                bank
                for base, weight in zip(model.models, model.weights, strict=True)
                if weight > 1e-12 and isinstance(base, RegularizedFusionPredictor)
                for bank in base.candidate["banks"]
            )
        )
    return []


def explicit_history(path, assessment, patient_id):
    if path is None:
        return []
    if assessment is None:
        raise ValueError(
            "An explicit assessment week is required with new measurements"
        )
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("observations"), list):
        raise TypeError("Use a patient-bound object containing an observations list")
    if str(raw.get("patient_id")) != str(patient_id):
        raise ValueError("Observed measurements belong to a different patient")
    
    
    return [
        {"week": float(r["week"]), "fvc_ml": float(r["fvc_ml"])}
        for r in raw["observations"]
    ]


def innovation_report(monitor, record, slope, history):
    """Evaluate each observed PFT against information strictly preceding it."""
    previous, report = [], []
    for current in sorted(history, key=lambda row: row["week"]):
        assessment = previous[-1]["week"] if previous else record["landmark_week"]
        prediction = monitor.predict(
            record, slope, previous, [current["week"]], assessment
        )
        mean = prediction["mean_fvc_ml"][0]
        sd = (
            prediction["model_based_upper_90_ml"][0]
            - prediction["model_based_lower_90_ml"][0]
        ) / (2 * 1.6448536269514722)
        residual = current["fvc_ml"] - mean
        report.append(
            {
                "week": current["week"],
                "observed_fvc_ml": current["fvc_ml"],
                "predicted_from_earlier_information_ml": mean,
                "innovation_ml": residual,
                "standardized_innovation": residual / sd,
                "outside_three_SD_model_reference": bool(abs(residual) > 3 * sd),
                "interpretation": "Descriptive model discrepancy; not a diagnosis or calibrated risk",
            }
        )
        previous.append(current)
    return report


def contributing_bank_sets(model):
    if isinstance(model, RegularizedFusionPredictor):
        return [model.candidate["banks"]]
    if isinstance(model, StackedForecastPredictor):
        return [
            base.candidate["banks"]
            for base, weight in zip(model.models, model.weights, strict=True)
            if weight > 1e-12 and isinstance(base, RegularizedFusionPredictor)
        ]
    return []


def verify_cached_text_input(feature_manifest, record, banks):
    """A cached text vector must belong to these original baseline values."""
    bank = "qwen_base_clinical"
    if bank not in banks:
        return
    spec = json.loads(Path(feature_manifest).read_text())["encoders"][bank]
    baseline = safe_record({**record, "features_path": None})
    expected = hashlib.sha256(baseline["prompt"].encode()).hexdigest()
    if spec.get("baseline_prompt_sha256") != expected:
        raise ValueError(
            "Cached foundation text does not match the original baseline snapshot"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-manifest", type=Path)
    parser.add_argument("--observations-json", type=Path)
    parser.add_argument("--assessment-week", type=float)
    parser.add_argument("--weeks", type=float, nargs="+")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--update-mode", choices=["gaussian", "blend"], default="gaussian"
    )
    parser.add_argument(
        "--blend-checkpoint", type=Path, default=ROOT / "checkpoints/dynamic_blend_v1"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/regularized_fusion_v2/qwen_nv_glint_cv",
    )
    parser.add_argument(
        "--monitor-checkpoint",
        type=Path,
        default=ROOT / "checkpoints/sequential_monitor_v1",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh forecast output path")
    record = safe_record(json.loads(args.record_json.read_text()))
    if record["task"] != "fibrosis" or is_comet(record):
        raise ValueError(
            "This monitoring replay covers OSIC fibrosis; use predict_lung_research.py for COMET or COPD"
        )
    history = explicit_history(
        args.observations_json, args.assessment_week, record["patient_id"]
    )
    assessment = float(
        record["landmark_week"]
        if args.assessment_week is None
        else args.assessment_week
    )
    weeks = np.asarray(args.weeks or [assessment + 13, assessment + 26], float)
    if (
        not np.isfinite(assessment)
        or assessment < record["landmark_week"]
        or not np.isfinite(weeks).all()
        or (weeks <= assessment).any()
    ):
        raise ValueError("Requested forecasts must follow the current assessment")
    model, kind, cfg = load_forecaster(args.checkpoint)
    needed = required_banks(model)
    metadata = cfg.get("metadata", {})
    banks, receipts = (
        ({}, {})
        if isinstance(model, TwoScaleForecaster)
        else read_feature_vectors(args.feature_manifest, record["patient_id"], metadata)
    )
    verify_cached_text_input(args.feature_manifest, record, banks)
    qwen = "qwen_base_clinical"
    if qwen not in banks and any(
        qwen in group and all(bank in banks for bank in group if bank != qwen)
        for group in contributing_bank_sets(model)
    ):
        if not torch.cuda.is_available() or not args.device.startswith("cuda"):
            raise RuntimeError("Original foundation text encoding requires a CUDA GPU")
        from lungct.foundation_text import FrozenClinicalTextEncoder

        manifest = bound_text_manifest(metadata)
        encoder = FrozenClinicalTextEncoder.from_manifest(manifest, ROOT, args.device)
        banks[qwen] = encoder.encode([record])
        receipts[qwen] = {
            "generated_from_baseline_only": True,
            "supervised_adapters_used": False,
        }
    times = (weeks - record["baseline_week"]) / 52
    if isinstance(model, TwoScaleForecaster):
        if history:
            raise ValueError(
                "The Gaussian monitor currently requires a linear prior; choose the stacked or regularized forecaster"
            )
        predicted = model.predict([record], times)[0]
        parts = model.components([record])
        model_details = {
            "annual_component_ml_per_year": float(
                1000 * parts["annual_slope_liters"][0]
            ),
            "transient_level_component_ml": float(1000 * parts["transient_liters"][0]),
        }
        prior_output = None
    else:
        prior_output = model.slopes([record], banks)
        slope = float(prior_output["slope_1000ml_per_year"][0])
        predicted = record["baseline_fvc_ml"] + 1000 * slope * times
        model_details = {"baseline_prior_annual_change_ml": 1000 * slope}
        if isinstance(model, StackedForecastPredictor):
            model_details.update(
                base_weights={
                    name: float(w)
                    for name, w in zip(model.names, model.weights, strict=True)
                },
                active_base_clinical_fallback=bool(
                    prior_output["weighted_base_clinical_fallback"][0]
                ),
            )
        else:
            model_details["clinical_fallback"] = bool(
                prior_output["clinical_fallback"][0]
            )
    posterior = None
    innovations = []
    if history:
        if args.update_mode == "blend":
            from lungct.dynamic_blend import DynamicBlend

            blend = DynamicBlend.load(args.blend_checkpoint)
            monitor = blend.monitor
            posterior = blend.predict(record, slope, history, weeks, assessment)
            model_details["followup_blend_weights"] = posterior["weights_used"]
        else:
            monitor = TrajectoryMonitor.load(args.monitor_checkpoint)
            posterior = monitor.predict(record, slope, history, weeks, assessment)
        predicted = np.asarray(posterior["mean_fvc_ml"])
        innovations = innovation_report(monitor, record, slope, history)
    changes = forecast_changes(record["baseline_fvc_ml"], predicted)
    forecasts = []
    for i, (week, value) in enumerate(zip(weeks, predicted, strict=True)):
        outside = bool(week > record["landmark_week"] + 52)
        row = {
            "week": float(week),
            "weeks_after_current_assessment": float(week - assessment),
            "mean_fvc_ml": float(value),
            "change_from_original_baseline_ml": changes["change_ml"][i],
            "change_percent_of_original_baseline": changes[
                "change_percent_of_baseline"
            ][i],
            "outside_original_52_week_study_horizon": outside,
            "abstain_from_interpretation": bool(outside or value <= 0),
        }
        if posterior and "model_based_lower_90_ml" in posterior:
            row.update(
                model_based_pointwise_lower_90_ml=posterior["model_based_lower_90_ml"][
                    i
                ],
                model_based_pointwise_upper_90_ml=posterior["model_based_upper_90_ml"][
                    i
                ],
            )
        forecasts.append(row)
    result = {
        "patient_id": record["patient_id"],
        "task": "fibrosis",
        "research_only": True,
        "checkpoint": str(args.checkpoint.resolve()),
        "model_type": kind,
        "assessment_week": assessment,
        "initial_assessment_week": record["landmark_week"],
        "observations_used": len(history),
        "update_mode": args.update_mode if history else "none",
        "measurement_innovations": innovations,
        "required_foundation_banks": needed,
        "foundation_banks_used": list(
            dict.fromkeys(
                bank
                for group in contributing_bank_sets(model)
                if all(b in banks for b in group)
                for bank in group
            )
        ),
        "feature_receipts": receipts,
        "model_details": model_details,
        "forecasts": forecasts,
        "training_reference_support": support_report(
            args.checkpoint, clinical_features([record])
        ),
        "uncertainty_status": posterior["uncertainty_status"]
        if posterior
        else "No matched clinical prediction-interval calibration",
        "validation_scope": "Time-ordered replay on reused OSIC patients; no independent prospective clinical validation",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "observations_used": len(history)}))


if __name__ == "__main__":
    main()
