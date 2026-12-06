#!/usr/bin/env python3
"""Fit two tiny trajectory mixtures before reused-validation replay."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from train_sequential_monitor import (
    paired_difference,
    predict_priors,
    records,
    replay_cases,
    sha,
    write,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.dynamic_blend import (
    BASE_METHODS,
    DynamicBlend,
    base_predictions,
    fit_convex_weights,
)
from lungct.sequential_monitor import TrajectoryMonitor


def fitting_arrays(rows, by_id, monitor, updates, target_start):
    predictions, targets, patients = [], [], []
    for case in replay_cases(rows, updates, target_start):
        row = case["record"]
        weeks = [t["week"] for t in case["targets"]]
        predictions.append(
            base_predictions(
                row,
                by_id[row["patient_id"]],
                case["history"],
                weeks,
                case["assessment"],
                monitor,
            )
        )
        targets.extend(t["fvc_ml"] for t in case["targets"])
        patients.extend([row["patient_id"]] * len(weeks))
    return np.concatenate(predictions), np.asarray(targets, float), np.asarray(patients)


def evaluate(rows, priors, blend, updates, target_start):
    methods = {
        name: [] for name in ["blend", "static_prior", "latest_fvc", "GP_updated"]
    }
    for case in replay_cases(rows, updates, target_start):
        row = case["record"]
        weeks = [t["week"] for t in case["targets"]]
        truth = np.asarray([t["fvc_ml"] for t in case["targets"]], float)
        result = blend.predict(
            row, priors[row["patient_id"]], case["history"], weeks, case["assessment"]
        )
        predictions = {
            "blend": result["mean_fvc_ml"],
            **result["component_predictions_ml"],
        }
        for method, predicted in predictions.items():
            error = np.asarray(predicted) - truth
            methods[method].append(
                {
                    "patient_id": row["patient_id"],
                    "updates": updates,
                    "assessment_week": case["assessment"],
                    "visits": len(weeks),
                    "mae_ml": float(np.abs(error).mean()),
                    "mse_ml2": float(np.square(error).mean()),
                    "bias_ml": float(error.mean()),
                    "forecast_weeks": weeks,
                    "predicted_fvc_ml": list(predicted),
                    "observed_fvc_ml": truth.tolist(),
                }
            )
    metrics = {
        name: {
            "patients": len(items),
            "visits": sum(p["visits"] for p in items),
            "patient_weighted_mae_ml": float(np.mean([p["mae_ml"] for p in items])),
            "patient_weighted_rmse_ml": float(
                np.sqrt(np.mean([p["mse_ml2"] for p in items]))
            ),
        }
        for name, items in methods.items()
    }
    return {
        "metrics": metrics,
        "patient_predictions": methods,
        "identical_patients_and_future_targets": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/dynamic_blend_v1.json"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output, checkpoint = ROOT / config["output_dir"], ROOT / config["checkpoint_dir"]
    if output.exists() or checkpoint.exists():
        raise FileExistsError("Choose fresh blend output paths")
    output.mkdir(parents=True)
    protocol = {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "config_sha256": sha(args.config),
        "script_sha256": sha(__file__),
        "model_module_sha256": sha(ROOT / "src/lungct/dynamic_blend.py"),
        "monitor_source_sha256": sha(ROOT / "src/lungct/sequential_monitor.py"),
        "replay_source_sha256": sha(ROOT / "scripts/train_sequential_monitor.py"),
        "validation_not_opened": True,
        "no_validation_hyperparameter_selection": True,
    }
    write(output / "protocol_lock.json", protocol)
    train = records(ROOT / config["training_manifest"], "train", 65)
    oof_path = ROOT / config["training_prior_oof"]
    oof = json.loads(oof_path.read_text())
    by_id = {
        r["patient_id"]: r["slope_1000ml_per_year"] for r in oof["patient_predictions"]
    }
    if set(by_id) != {r["patient_id"] for r in train}:
        raise ValueError("OOF prior identity mismatch")
    fold_values = oof["outer_fold_by_patient"]
    fold_by_id = (
        dict(
            zip(
                [r["patient_id"] for r in oof["patient_predictions"]],
                fold_values,
                strict=True,
            )
        )
        if isinstance(fold_values, list)
        else fold_values
    )
    for row in train:
        pid = row["patient_id"]
        cfg = json.loads(
            (
                ROOT
                / config["training_prior_outer_checkpoints"]
                / f"fold_{fold_by_id[pid]}"
                / "model_config.json"
            ).read_text()
        )["metadata"]
        if pid in cfg["training_patient_ids"] or pid not in cfg["held_out_patient_ids"]:
            raise ValueError("Prior was not fitted excluding the patient's outcomes")
    monitor = TrajectoryMonitor.load(ROOT / config["monitor_checkpoint"])
    weights, fits = {}, {}
    for count in config["updates"]:
        x, y, ids = fitting_arrays(
            train, by_id, monitor, count, config["target_start_index"]
        )
        weights[str(count)], fits[str(count)] = fit_convex_weights(
            x,
            y,
            ids,
            config["regularization_toward_uniform"],
            config["absolute_loss_smoothing_liters"],
        )
    blend = DynamicBlend(weights, monitor)
    blend.save(
        checkpoint,
        ROOT / config["monitor_checkpoint"],
        {
            "training_manifest_sha256": sha(ROOT / config["training_manifest"]),
            "training_OOF_prior_sha256": sha(oof_path),
            "fitting_patients": 65,
            "fits": fits,
            "OOF_prior_patient_exclusion_verified": True,
            "training_score_is_unbiased_OOF_estimate": False,
            "monitor_nuisance_fit_uses_all65_training_outcomes": True,
        },
    )
    locked = {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}
    write(
        output / "selection_locked_before_validation.json",
        {
            "checkpoint_sha256": locked,
            "weights": {key: value.tolist() for key, value in weights.items()},
            "validation_opened": False,
        },
    )
    write(
        output / "fitting.json",
        {
            "fits": fits,
            "weights": {key: value.tolist() for key, value in weights.items()},
            "fitting_scores_not_unbiased_OOF": True,
        },
    )
    validation = records(ROOT / config["validation_manifest"], "validation", 29)
    if {r["patient_id"] for r in train} & {r["patient_id"] for r in validation}:
        raise ValueError("Patient partitions overlap")
    results, paired = {}, {}
    for kind in ["clinical", "fusion"]:
        slopes = predict_priors(ROOT / config[f"{kind}_prior_checkpoint"], validation)
        priors = dict(zip([r["patient_id"] for r in validation], slopes, strict=True))
        for count in config["updates"]:
            name = f"{kind}_updates_{count}"
            result = evaluate(
                validation, priors, blend, count, config["target_start_index"]
            )
            results[name] = result
            paired[name] = {
                f"blend_minus_{reference}": paired_difference(
                    result["patient_predictions"]["blend"],
                    result["patient_predictions"][reference],
                    config["paired_patient_bootstrap_draws"],
                    config["seed"],
                )
                for reference in BASE_METHODS
            }
    if locked != {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}:
        raise AssertionError("Blend changed during validation")
    write(output / "evaluations.json", results)
    summary = {
        "status": "completed_training_only_dynamic_blend_replay",
        "weights": {
            key: dict(zip(BASE_METHODS, value.tolist(), strict=True))
            for key, value in weights.items()
        },
        "fitting": fits,
        "metrics": {k: v["metrics"] for k, v in results.items()},
        "paired_comparisons": paired,
        "validation_used_for_fitting_or_selection": False,
        "fitting_scores_are_unbiased_OOF": False,
        "nuisance_model_uses_all65_training_outcomes": True,
        "fresh_independent_validation": False,
        "all_evaluation_targets_start_at_ordered_index": 2,
        "fitted_weights_unchanged_during_evaluation": True,
        "source_sha256": {
            "src/lungct/dynamic_blend.py": sha(ROOT / "src/lungct/dynamic_blend.py"),
            "scripts/train_dynamic_blend.py": sha(__file__),
            "configs/dynamic_blend_v1.json": sha(args.config),
        },
    }
    write(output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
