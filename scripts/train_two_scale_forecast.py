#!/usr/bin/env python3
"""Nested patient selection of annual and strongly shrunk transient FVC bases."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_transport import observed_targets
from lungct.multi_encoder_fusion import CLINICAL_FEATURES, clinical_features
from lungct.prediction_support import TrainingSupport
from lungct.two_scale_forecast import TwoScaleForecaster, candidate_grid, evaluate_model


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_records(path, split, expected):
    if split not in {"train", "validation"}:
        raise ValueError("Only fitting and reused development validation permitted")
    records = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    records = [r for r in records if r.get("task") == "fibrosis"]
    if (
        len(records) != expected
        or len({r["patient_id"] for r in records}) != expected
        or any(r.get("split") != split for r in records)
    ):
        raise ValueError("Unexpected source partition or patient identities")
    clinical_features(records)
    observed_targets(records)
    return records


def simplicity(candidate):
    rank = {"persistence": 0, "linear": 1, "two_scale": 2}[candidate["kind"]]
    return (
        rank,
        candidate["transient_features"] == "clinical",
        candidate["loss"] == "huber",
        -(candidate.get("transient_alpha") or 0),
        -candidate["slope_alpha"],
        candidate["candidate_id"],
    )


def select_candidate(errors, fold_ids, candidates):
    errors = np.asarray(errors, dtype=float)
    fold_ids = np.asarray(fold_ids)
    if (
        errors.shape != (len(candidates), len(fold_ids))
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Need one finite OOF error per candidate and patient")
    means = errors.mean(1)
    best = min(
        range(len(candidates)), key=lambda i: (means[i], simplicity(candidates[i]))
    )
    fold_means = np.asarray(
        [errors[best, fold_ids == f].mean() for f in sorted(set(fold_ids))]
    )
    se = (
        float(fold_means.std(ddof=1) / np.sqrt(len(fold_means)))
        if len(fold_means) > 1
        else 0.0
    )
    eligible = np.flatnonzero(means <= means[best] + se + 1e-12)
    conservative = int(
        min(eligible, key=lambda i: (simplicity(candidates[i]), means[i]))
    )
    return {
        "minimum_index": int(best),
        "one_SE_index": conservative,
        "minimum_candidate": candidates[best],
        "one_SE_candidate": candidates[conservative],
        "minimum_OOF_MAE_ml": float(means[best]),
        "one_SE_OOF_MAE_ml": float(means[conservative]),
        "one_SE_threshold_ml": float(means[best] + se),
        "fold_mean_SE_ml": se,
        "eligible_candidates": len(eligible),
        "one_SE_is_confidence_interval": False,
    }


def cross_validate(records, candidates, config, folds, seed, output=None):
    """Refit the complete baseline scaler and model inside every patient fold."""
    assignments = np.full(len(records), -1, dtype=int)
    errors = np.full((len(candidates), len(records)), np.nan)
    details = []
    fits = 0
    for fold, (fit_idx, holdout_idx) in enumerate(
        KFold(folds, shuffle=True, random_state=seed).split(records)
    ):
        assignments[holdout_idx] = fold
        fit = [records[i] for i in fit_idx]
        holdout = [records[i] for i in holdout_idx]
        if {r["patient_id"] for r in fit} & {r["patient_id"] for r in holdout}:
            raise ValueError("Patient fold overlap")
        for i, candidate in enumerate(candidates):
            model = TwoScaleForecaster.fit(
                fit, candidate, config["device"], config["huber_delta_liters"]
            )
            assessment = evaluate_model(model, holdout)
            errors[i, holdout_idx] = [
                r["mae_ml"] for r in assessment["patient_predictions"]
            ]
            fits += 1
        details.append(
            {
                "fold": fold,
                "fit_patient_ids": [r["patient_id"] for r in fit],
                "holdout_patient_ids": [r["patient_id"] for r in holdout],
            }
        )
    if not np.isfinite(errors).all():
        raise ValueError("Missing out-of-fold assessment")
    selection = select_candidate(errors, assignments, candidates)
    if output is not None:
        write(
            output / "cv.json",
            {
                "folds": details,
                "assignments": assignments.tolist(),
                "selection": selection,
                "candidate_patient_MAE_ml": errors.tolist(),
                "candidate_mean_MAE_ml": errors.mean(1).tolist(),
            },
        )
    return selection, errors, assignments, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/forecast_two_scale_v1.json"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output, checkpoint = ROOT / config["output_dir"], ROOT / config["checkpoint_dir"]
    if (output / "protocol_lock.json").exists():
        raise FileExistsError("Choose fresh two-scale study output paths")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if config["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA solver unavailable")
    started = time.monotonic()
    training_path = ROOT / config["training_manifest"]
    train = read_records(training_path, "train", config["expected_training_patients"])
    candidates = candidate_grid(config)
    protocol = {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "candidates": candidates,
        "training_manifest_sha256": sha(training_path),
        "training_patient_ids": [r["patient_id"] for r in train],
        "sources": {
            p: sha(ROOT / p)
            for p in [
                "src/lungct/two_scale_forecast.py",
                "scripts/train_two_scale_forecast.py",
                "src/lungct/clinical_transport.py",
                "src/lungct/multi_encoder_fusion.py",
            ]
        },
        "validation_not_opened_before_selection": True,
        "old_test_or_calibration_used": False,
        "downstream_supervised_Qwen_features_used": False,
        "clinical_only_temporal_shape_experiment": True,
    }
    write(output / "protocol_lock.json", protocol)
    print(
        json.dumps(
            {
                "event": "protocol_locked_before_validation",
                "candidates": len(candidates),
            }
        ),
        flush=True,
    )
    nested_patients, nested_visits, outer_records = [], [], []
    total_fits = 0
    with threadpool_limits(limits=4):
        for fold, (fit_idx, holdout_idx) in enumerate(
            KFold(
                config["outer_folds"], shuffle=True, random_state=config["seed"]
            ).split(train)
        ):
            fit, holdout = [train[i] for i in fit_idx], [train[i] for i in holdout_idx]
            selection, _, _, fit_count = cross_validate(
                fit,
                candidates,
                config,
                config["inner_folds"],
                config["seed"] + 1000 + fold,
                output / "nested" / f"fold_{fold}",
            )
            total_fits += fit_count
            model = TwoScaleForecaster.fit(
                fit,
                selection["minimum_candidate"],
                config["device"],
                config["huber_delta_liters"],
            )
            model.save(
                checkpoint / "nested" / f"fold_{fold}",
                {
                    "training_patient_ids": [r["patient_id"] for r in fit],
                    "selection": selection,
                },
            )
            assessment = evaluate_model(model, holdout)
            nested_patients.extend(assessment["patient_predictions"])
            nested_visits.extend(assessment["visit_predictions"])
            outer_records.append(
                {
                    "fold": fold,
                    "fit_patient_ids": [r["patient_id"] for r in fit],
                    "holdout_patient_ids": [r["patient_id"] for r in holdout],
                    "selection": selection,
                    "metrics": assessment["metrics"],
                }
            )
            print(
                json.dumps(
                    {
                        "event": "outer_fold",
                        "fold": fold,
                        "candidate": selection["minimum_candidate"],
                        "metrics": assessment["metrics"],
                    }
                ),
                flush=True,
            )
        final_selection, errors, _assignments, fit_count = cross_validate(
            train,
            candidates,
            config,
            config["final_selection_folds"],
            config["seed"] + 9999,
            output / "final_selection",
        )
        total_fits += fit_count
        means = errors.mean(1)
        linear = [i for i, c in enumerate(candidates) if c["kind"] == "linear"]
        curves = [i for i, c in enumerate(candidates) if c["kind"] == "two_scale"]
        reference = next(
            i
            for i, c in enumerate(candidates)
            if c["kind"] == "linear"
            and c["loss"] == "ridge"
            and c["slope_alpha"] == 1.0
        )
        roles = {
            "selected_cv": final_selection["minimum_index"],
            "one_SE": final_selection["one_SE_index"],
            "best_linear_cv": min(linear, key=lambda i: means[i]),
            "best_two_scale_cv": min(curves, key=lambda i: means[i]),
            "clinical_reference_alpha1": reference,
            "persistence": 0,
        }
        models, role_metadata = {}, {}
        for role, index in roles.items():
            model = TwoScaleForecaster.fit(
                train, candidates[index], config["device"], config["huber_delta_liters"]
            )
            directory = checkpoint / role
            directory.mkdir(parents=True, exist_ok=True)
            support_path = directory / "training_support.json"
            TrainingSupport.fit(clinical_features(train), CLINICAL_FEATURES).save(
                support_path
            )
            metadata = {
                "role": role,
                "training_patient_ids": [r["patient_id"] for r in train],
                "training_only_OOF_MAE_ml": float(means[index]),
                "training_support_sha256": sha(support_path),
                "training_support_source_sha256": sha(
                    ROOT / "src/lungct/prediction_support.py"
                ),
            }
            model.save(directory, metadata)
            models[role] = model
            role_metadata[role] = {
                "candidate": candidates[index],
                "checkpoint": str(directory.relative_to(ROOT)),
                "training_only_OOF_MAE_ml": float(means[index]),
                "model_config_sha256": sha(directory / "model_config.json"),
                "model_state_sha256": sha(directory / "model.npz"),
            }
        lock = {
            "selected_before_validation": True,
            "selection": final_selection,
            "roles": role_metadata,
            "protocol_sha256": sha(output / "protocol_lock.json"),
        }
        write(output / "selection_locked_before_validation.json", lock)
        lock_sha = sha(output / "selection_locked_before_validation.json")
        print(
            json.dumps(
                {
                    "event": "selection_locked_before_validation",
                    "selection": final_selection,
                }
            ),
            flush=True,
        )
        validation_path = ROOT / config["validation_manifest"]
        validation = read_records(
            validation_path, "validation", config["expected_validation_patients"]
        )
        if {r["patient_id"] for r in train} & {r["patient_id"] for r in validation}:
            raise ValueError("Training and reused validation overlap")
        for role, model in models.items():
            evaluation = {
                "training": evaluate_model(model, train),
                "validation": evaluate_model(model, validation),
            }
            write(output / "evaluations" / f"{role}.json", evaluation)
            role_metadata[role].update(
                {key: value["metrics"] for key, value in evaluation.items()}
            )
            reloaded = TwoScaleForecaster.load(checkpoint / role)
            if not np.array_equal(
                reloaded.predict(train, [0, 0.5, 1]), model.predict(train, [0, 0.5, 1])
            ):
                raise AssertionError("Saved temporal predictor changed outputs")
    if sha(output / "selection_locked_before_validation.json") != lock_sha:
        raise AssertionError("Selector changed after validation")
    nested = {
        "metrics": {
            "patient_weighted_mae_ml": float(
                np.mean([r["mae_ml"] for r in nested_patients])
            ),
            "patient_weighted_rmse_ml": float(
                np.sqrt(np.mean([r["mse_ml2"] for r in nested_patients]))
            ),
            "patients": len(nested_patients),
            "visits": len(nested_visits),
        },
        "patient_predictions": nested_patients,
        "visit_predictions": nested_visits,
        "outer_folds": outer_records,
    }
    write(output / "nested_oof_evaluation.json", nested)
    summary = {
        "status": "completed_training_only_nested_two_scale_study",
        "candidate_count": len(candidates),
        "candidate_fits": total_fits,
        "CUDA_candidate_fits": total_fits - total_fits // len(candidates),
        "persistence_control_evaluations": total_fits // len(candidates),
        "device": config["device"],
        "gpu": torch.cuda.get_device_name(config["device"]),
        "nested_selector_metrics": nested["metrics"],
        "selection": final_selection,
        "roles": role_metadata,
        "validation_selection_lock_sha256": lock_sha,
        "validation_hyperparameter_selection": False,
        "validation_reuses_old_development_patients": True,
        "independent_clinical_validation": False,
        "downstream_supervised_Qwen_outputs_used": False,
        "pretrained_weights_updated": 0,
        "seconds": time.monotonic() - started,
        "peak_allocated_GPU_bytes": torch.cuda.max_memory_allocated(config["device"]),
        "source_hashes": protocol["sources"],
        "training_manifest_sha256": sha(training_path),
        "validation_manifest_sha256": sha(validation_path),
    }
    write(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
