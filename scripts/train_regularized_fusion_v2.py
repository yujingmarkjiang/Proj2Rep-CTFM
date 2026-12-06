#!/usr/bin/env python3
"""Expanded frozen-feature nested CV with a prespecified cross-fit ensemble."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.multi_encoder_fusion import CLINICAL_FEATURES
from lungct.prediction_support import TrainingSupport
from lungct.regularized_fusion import (
    RegularizedFusionPredictor,
    batched_solve,
    candidate_grid,
    clinical_features,
    fit_transforms,
    kernel_components,
    patient_errors,
    select_candidate,
    slope_statistics,
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_records(path, split, expected):
    if split not in {"train", "validation"}:
        raise ValueError("Only current fitting and development validation allowed")
    records = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    records = [r for r in records if r.get("task") == "fibrosis"]
    if len(records) != expected or any(r.get("split") != split for r in records):
        raise ValueError("Wrong source partition or patient count")
    ids = [str(r["patient_id"]) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Patient identities must be unique")
    clinical_features(records)
    slope_statistics(records)
    return records


def load_banks(records, config):
    banks, receipts = {}, {}
    for bank in config["bank_order"]:
        manifest_path = ROOT / config["feature_manifests"][bank]
        manifest = json.loads(manifest_path.read_text())
        entries = {}
        for row in manifest["records"]:
            pid = row["patient_id"]
            if pid in entries:
                raise ValueError("Duplicate image feature patient")
            entries[pid] = row
        arrays, files = [], []
        for record in records:
            row = entries[record["patient_id"]]
            path = ROOT / row["features_path"]
            expected = row.get("features_sha256", row.get("feature_sha256"))
            if sha(path) != expected:
                raise ValueError(f"Frozen feature checksum mismatch: {path}")
            value = np.asarray(np.load(path, allow_pickle=False), dtype=float).reshape(
                -1
            )
            if (
                value.shape != (config["feature_dimensions"][bank],)
                or not np.isfinite(value).all()
            ):
                raise ValueError("Frozen image vector shape or finiteness mismatch")
            arrays.append(value)
            files.append(
                {
                    "patient_id": record["patient_id"],
                    "path": str(path.relative_to(ROOT)),
                    "sha256": expected,
                }
            )
        banks[bank] = np.stack(arrays)
        receipts[bank] = {
            "manifest_path": str(manifest_path.relative_to(ROOT)),
            "manifest_sha256": sha(manifest_path),
            "revision": manifest.get(
                "revision", manifest.get("provenance", {}).get("revision")
            ),
            "repo": manifest.get(
                "repo",
                manifest.get("model", manifest.get("provenance", {}).get("repo_id")),
            ),
            "feature_dimension": config["feature_dimensions"][bank],
            "files": files,
        }
    return banks, receipts


def subset_banks(banks, indices):
    return {key: values[indices] for key, values in banks.items()}


def cross_validate(records, banks, candidates, config, folds, seed, output, device):
    n = len(records)
    oof = np.full((len(candidates), n), np.nan)
    fold_ids = np.full(n, -1)
    fit_receipts = []
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (fit, held) in enumerate(splitter.split(np.arange(n))):
        tr = [records[i] for i in fit]
        va = [records[i] for i in held]
        tr_banks, va_banks = subset_banks(banks, fit), subset_banks(banks, held)
        transforms = fit_transforms(
            tr, tr_banks, max(config["pca_components"]), config["bank_order"]
        )
        kernels, cross, availability = kernel_components(
            transforms, va, va_banks, candidates
        )
        if not all(a.all() for a in availability.values()):
            raise ValueError("The matched fitting benchmark requires all image banks")
        w, y = slope_statistics(tr)
        predicted, _ = batched_solve(kernels, cross, w, y, device)
        oof[:, held] = predicted
        fold_ids[held] = fold
        fit_receipts.append(
            {
                "fold": fold,
                "fitting_patient_ids": [r["patient_id"] for r in tr],
                "held_out_patient_ids": [r["patient_id"] for r in va],
                "transforms_training_rows": transforms["training_rows"],
                "all_transform_and_kernel_bandwidth_fit_on_fitting_rows_only": True,
                "actual_cuda_regression_solves": len(candidates),
            }
        )
    errors = patient_errors(records, oof)
    selection = select_candidate(errors, fold_ids, candidates)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "oof_predictions.npz",
        slopes=oof,
        patient_mae_ml=errors,
        fold_ids=fold_ids,
        patient_ids=np.asarray([r["patient_id"] for r in records]),
    )
    write_json(output / "fold_receipts.json", fit_receipts)
    write_json(output / "selection.json", selection)
    return selection, oof, errors, fold_ids


def evaluate(records, slopes):
    slopes = np.asarray(slopes)
    patients, visits = [], []
    for i, record in enumerate(records):
        times = (
            np.asarray([r["week"] for r in record["targets"]]) - record["baseline_week"]
        ) / 52
        actual = np.asarray([r["fvc_ml"] for r in record["targets"]])
        prediction = record["baseline_fvc_ml"] + 1000 * slopes[i] * times
        error = prediction - actual
        patients.append(
            {
                "patient_id": record["patient_id"],
                "slope_1000ml_per_year": float(slopes[i]),
                "mae_ml": float(np.abs(error).mean()),
                "mse_ml2": float(np.square(error).mean()),
                "visits": len(times),
            }
        )
        for target, time_value, truth, forecast in zip(
            record["targets"], times, actual, prediction, strict=True
        ):
            visits.append(
                {
                    "patient_id": record["patient_id"],
                    "week": target["week"],
                    "elapsed_years": float(time_value),
                    "observed_fvc_ml": float(truth),
                    "predicted_fvc_ml": float(forecast),
                    "error_ml": float(forecast - truth),
                }
            )
    return {
        "metrics": {
            "patient_weighted_mae_ml": float(np.mean([r["mae_ml"] for r in patients])),
            "patient_weighted_rmse_ml": float(
                np.sqrt(np.mean([r["mse_ml2"] for r in patients]))
            ),
            "patients": len(patients),
            "visits": len(visits),
        },
        "patient_predictions": patients,
        "visit_predictions": visits,
    }


def fit_and_save(
    records, banks, candidate, config, receipt, directory, device, metadata=None
):
    combined = {
        "bank_order": config["bank_order"],
        "encoder_revisions": {b: r["revision"] for b, r in receipt.items()},
        "feature_dimensions": config["feature_dimensions"],
        "bank_modalities": config["bank_modalities"],
        "projection_fit_components": max(config["pca_components"]),
        "source_receipts": receipt,
        "training_patient_ids": [r["patient_id"] for r in records],
        "no_supervised_Qwen_inputs": True,
        "baseline_only_inputs": True,
        **(metadata or {}),
    }
    predictor = RegularizedFusionPredictor.fit(
        records, banks, candidate, device, combined
    )
    if combined.get("role"):
        Path(directory).mkdir(parents=True, exist_ok=True)
        support_path = Path(directory) / "training_support.json"
        TrainingSupport.fit(clinical_features(records), CLINICAL_FEATURES).save(
            support_path
        )
        predictor.metadata["training_support_sha256"] = sha(support_path)
        predictor.metadata["training_support_source_sha256"] = sha(
            ROOT / "src/lungct/prediction_support.py"
        )
    predictor.save(directory)
    return predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/regularized_fusion_v2.json"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("The scheduled regularized selection uses a CUDA GPU")
    torch.set_num_threads(4)
    torch.cuda.set_device(torch.device(args.device))
    torch.use_deterministic_algorithms(True)
    output, checkpoint = ROOT / config["result_dir"], ROOT / config["checkpoint_dir"]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "locked_config.json").exists():
        raise FileExistsError("Choose fresh regularized experiment output paths")
    candidates = candidate_grid(config)
    write_json(output / "locked_config.json", config)
    write_json(output / "candidate_grid.json", candidates)
    source_hashes = {
        path: sha(ROOT / path)
        for path in [
            "src/lungct/regularized_fusion.py",
            "src/lungct/multi_encoder_fusion.py",
            "scripts/train_regularized_fusion_v2.py",
            "src/lungct/prediction_support.py",
        ]
    }
    write_json(
        output / "source_receipt.json",
        {
            "source_sha256": source_hashes,
            "candidate_count": len(candidates),
            "prespecified_before_outcome_selection": True,
            "supervised_Qwen_cache_or_model_opened": False,
        },
    )
    started = time.monotonic()
    training = read_records(
        ROOT / config["training_manifest"],
        "train",
        config["expected_training_patients"],
    )
    banks, receipts = load_banks(training, config)
    write_json(
        output / "training_source_receipt.json",
        {
            "outcome_manifest": config["training_manifest"],
            "outcome_sha256": sha(ROOT / config["training_manifest"]),
            "banks": receipts,
            "validation_outcomes_not_yet_opened": True,
        },
    )
    nested_slopes = np.full(len(training), np.nan)
    nested_ids = np.full(len(training), -1)
    nested_selections = []
    outer = KFold(
        n_splits=config["outer_folds"], shuffle=True, random_state=config["seed"]
    )
    with threadpool_limits(limits=4):
        for fold, (fit, held) in enumerate(outer.split(np.arange(len(training)))):
            rows = [training[i] for i in fit]
            fit_banks = subset_banks(banks, fit)
            selection, _, _, _ = cross_validate(
                rows,
                fit_banks,
                candidates,
                config,
                config["inner_folds"],
                config["seed"] + 1000 + fold,
                output / "nested" / f"fold_{fold}" / "inner",
                args.device,
            )
            selected = selection["selected_candidate"]
            model = fit_and_save(
                rows,
                fit_banks,
                selected,
                config,
                receipts,
                checkpoint / "nested" / f"fold_{fold}",
                args.device,
                {
                    "outer_fold": fold,
                    "held_out_patient_ids": [training[i]["patient_id"] for i in held],
                },
            )
            prediction = model.slopes(
                [training[i] for i in held], subset_banks(banks, held)
            )["slope_1000ml_per_year"]
            nested_slopes[held] = prediction
            nested_ids[held] = fold
            nested_selections.append(
                {
                    "outer_fold": fold,
                    "fitting_patient_ids": [r["patient_id"] for r in rows],
                    "held_out_patient_ids": [training[i]["patient_id"] for i in held],
                    **selection,
                }
            )
            print(
                json.dumps(
                    {
                        "event": "outer_fold_complete",
                        "fold": fold,
                        "selected": selected,
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
        nested_evaluation = evaluate(training, nested_slopes)
        write_json(
            output / "nested_oof_evaluation.json",
            {
                **nested_evaluation,
                "outer_fold_by_patient": nested_ids.tolist(),
                "scope": "Nested training-only internal patient CV; model selection repeated inside each outer fitting fold",
                "selections": nested_selections,
            },
        )
        selection, _oof, errors, _final_folds = cross_validate(
            training,
            banks,
            candidates,
            config,
            config["final_selection_folds"],
            config["seed"] + 9999,
            output / "final_selection",
            args.device,
        )
        scores = errors.mean(1)
        roles = {
            "selected_cv": selection["selected_index"],
            "minimum_oof": selection["minimum_mean_index"],
        }
        for role, wanted in config["locked_role_bank_sets"].items():
            indices = [i for i, c in enumerate(candidates) if c["banks"] == wanted]
            if indices:
                roles[role] = min(indices, key=lambda i: scores[i])
        roles["clinical_reference_alpha1"] = next(
            i
            for i, c in enumerate(candidates)
            if not c["banks"]
            and c["clinical_kind"] == "linear"
            and c["clinical_alpha"] == 1
        )
        selected_models = {}
        for role, index in roles.items():
            selected_models[role] = fit_and_save(
                training,
                banks,
                candidates[index],
                config,
                receipts,
                checkpoint / role,
                args.device,
                {
                    "role": role,
                    "selection_scope": "training-only OOF",
                    "oof_mae_ml": float(scores[index]),
                },
            )
        lock = {
            "secondary_ensemble": {
                "definition": "Equal-weight mean of slopes from the five outer-fold-selected models; each fitted on52 of65 patients",
                "member_checkpoints": [
                    str((checkpoint / "nested" / f"fold_{i}").relative_to(ROOT))
                    for i in range(config["outer_folds"])
                ],
                "dispersion": "Sample SD across the five fitted slopes, descriptive only; not a predictive interval",
                "chosen_before_validation_outcomes_opened": True,
            },
            "selection": selection,
            "roles": {
                r: {
                    "candidate_index": i,
                    "candidate": candidates[i],
                    "oof_mae_ml": float(scores[i]),
                }
                for r, i in roles.items()
            },
            "validation_outcomes_opened": False,
            "training_patient_ids": [r["patient_id"] for r in training],
            "candidate_grid_sha256": sha(output / "candidate_grid.json"),
            "nested_oof_sha256": sha(output / "nested_oof_evaluation.json"),
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json(output / "selection_locked_before_validation.json", lock)
        selection_sha = sha(output / "selection_locked_before_validation.json")
        print(
            json.dumps(
                {
                    "event": "selection_locked_before_validation",
                    "sha256": selection_sha,
                    "selected": selection,
                }
            ),
            flush=True,
        )

        
        validation = read_records(
            ROOT / config["validation_manifest"],
            "validation",
            config["expected_validation_patients"],
        )
        if {r["patient_id"] for r in validation} & {r["patient_id"] for r in training}:
            raise ValueError("Fitting and validation patient overlap")
        validation_banks, validation_receipts = load_banks(validation, config)
        final_results = {}
        for role, model in selected_models.items():
            result = {}
            for split, rows, images in [
                ("training", training, banks),
                ("validation", validation, validation_banks),
            ]:
                pred = model.slopes(rows, images)["slope_1000ml_per_year"]
                result[split] = evaluate(rows, pred)
            final_results[role] = {
                "candidate": model.candidate,
                "checkpoint": str((checkpoint / role).relative_to(ROOT)),
                **result,
            }
            write_json(output / "evaluations" / f"{role}.json", final_results[role])
        member_paths = [
            checkpoint / "nested" / f"fold_{i}" for i in range(config["outer_folds"])
        ]
        members = [RegularizedFusionPredictor.load(path) for path in member_paths]
        ensemble_slopes = np.stack(
            [
                member.slopes(validation, validation_banks)["slope_1000ml_per_year"]
                for member in members
            ]
        )
        ensemble_evaluation = evaluate(validation, ensemble_slopes.mean(0))
        ensemble_evaluation.update(
            definition=lock["secondary_ensemble"],
            per_patient_member_slopes_1000ml=ensemble_slopes.T.tolist(),
            between_fit_slope_sd_ml_per_year=(
                1000 * ensemble_slopes.std(0, ddof=1)
            ).tolist(),
            dispersion_is_not_predictive_uncertainty=True,
        )
        write_json(output / "evaluations/crossfit_ensemble.json", ensemble_evaluation)
        ensemble_dir = checkpoint / "crossfit_ensemble"
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            ensemble_dir / "model_config.json",
            {
                "model_type": "equal_weight_crossfit_regularized_fusion_ensemble_v1",
                "member_checkpoints": [str(path.resolve()) for path in member_paths],
                "member_config_sha256": [
                    sha(path / "model_config.json") for path in member_paths
                ],
                "selection_lock_sha256": selection_sha,
                "dispersion_is_not_predictive_uncertainty": True,
            },
        )
        TrainingSupport.fit(clinical_features(training), CLINICAL_FEATURES).save(
            ensemble_dir / "training_support.json"
        )
        summary = {
            "crossfit_ensemble": {
                "checkpoint": str(ensemble_dir.relative_to(ROOT)),
                "validation": ensemble_evaluation["metrics"],
                "secondary_prespecified_before_validation": True,
            },
            "status": "completed_nested_training_only_selection",
            "candidate_count": len(candidates),
            "nested_cv_metrics": nested_evaluation["metrics"],
            "selected_candidate": selection["selected_candidate"],
            "selected_training_only_oof_mae_ml": selection["selected_oof_mae_ml"],
            "roles": {
                r: {
                    "candidate": v["candidate"],
                    "checkpoint": v["checkpoint"],
                    "training": v["training"]["metrics"],
                    "validation": v["validation"]["metrics"],
                }
                for r, v in final_results.items()
            },
            "training_patients": len(training),
            "validation_patients": len(validation),
            "validation_selection_lock_sha256": selection_sha,
            "validation_outcomes_used_for_hyperparameters": False,
            "supervised_Qwen_used_for_model_selection": False,
            "foundation_Qwen_text_bank_used": "qwen_base_clinical"
            in config["bank_order"],
            "all_pretrained_parameters_frozen": True,
            "test_or_calibration_outcomes_opened": False,
            "fresh_independent_validation": False,
            "device": args.device,
            "gpu": torch.cuda.get_device_name(torch.device(args.device)),
            "actual_cuda_candidate_solves": len(candidates)
            * (
                config["outer_folds"] * config["inner_folds"]
                + config["final_selection_folds"]
            ),
            "elapsed_seconds": time.monotonic() - started,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(
                torch.device(args.device)
            ),
        }
        write_json(output / "summary.json", summary)
        write_json(
            output / "validation_source_receipt.json",
            {
                "outcome_manifest": config["validation_manifest"],
                "outcome_sha256": sha(ROOT / config["validation_manifest"]),
                "banks": validation_receipts,
                "selection_lock_sha256_before_read": selection_sha,
            },
        )
        with (output / "candidate_oof_scores.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "candidate_id",
                    "oof_mae_ml",
                    "banks",
                    "clinical_kind",
                    "clinical_alpha",
                    "pca_components",
                    "image_kind",
                    "image_scale",
                    "image_alpha",
                ],
            )
            writer.writeheader()
            for c, value in zip(candidates, scores, strict=True):
                writer.writerow(
                    {
                        k: json.dumps(c[k]) if k == "banks" else c[k]
                        for k in writer.fieldnames
                        if k != "oof_mae_ml"
                    }
                    | {"oof_mae_ml": float(value)}
                )
        if any(sha(ROOT / path) != value for path, value in source_hashes.items()):
            raise AssertionError(
                "A locked source implementation changed during training"
            )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
