#!/usr/bin/env python3
"""Same prespecified stacking, with a strict FP64 replay precision tolerance."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from train_regularized_fusion_v2 import load_banks, read_records

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_transport import ClinicalTransportModel, evaluate_slopes
from lungct.multi_encoder_fusion import CLINICAL_FEATURES, clinical_features
from lungct.prediction_support import TrainingSupport
from lungct.regularized_fusion import (
    RegularizedFusionPredictor,
    batched_solve,
    fit_transforms,
    kernel_components,
    patient_errors,
    slope_statistics,
)
from lungct.stacked_forecast import (
    StackedForecastPredictor,
    candidate_paths,
    select_path,
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def subset_banks(banks, indices):
    return {name: array[indices] for name, array in banks.items()}


class BaseFactory:
    """Each cached model is bound only to its exact fitting-patient subset."""

    def __init__(self, records, banks, config, receipts, device):
        self.records, self.banks, self.config = records, banks, config
        self.receipts, self.device = receipts, device
        self.cache, self.fit_receipts = {}, []
        self.cuda_kernel_solves = self.huber_fits = 0

    def get(self, indices):
        key = tuple(sorted(int(i) for i in indices))
        if key in self.cache:
            return self.cache[key]
        records = [self.records[i] for i in key]
        banks = subset_banks(self.banks, list(key))
        state = fit_transforms(
            records,
            banks,
            self.config["projection_fit_components"],
            self.config["bank_order"],
        )
        kernel_specs = [b for b in self.config["bases"] if b["kind"] == "kernel"]
        candidates = [b["candidate"] for b in kernel_specs]
        kernels, cross, _ = kernel_components(state, records, banks, candidates)
        weights, response = slope_statistics(records)
        _, duals = batched_solve(kernels, cross, weights, response, self.device)
        self.cuda_kernel_solves += len(candidates)
        metadata = {
            "bank_order": self.config["bank_order"],
            "bank_modalities": self.config["bank_modalities"],
            "encoder_revisions": {b: r["revision"] for b, r in self.receipts.items()},
            "feature_dimensions": self.config["feature_dimensions"],
            "source_receipts": self.receipts,
            "training_patient_ids": [r["patient_id"] for r in records],
            "projection_fit_components": self.config["projection_fit_components"],
            "supervised_Qwen_used": False,
        }
        kernel_models = {}
        for i, spec in enumerate(kernel_specs):
            candidate = spec["candidate"]
            clinical_index = next(
                j
                for j, other in enumerate(candidates)
                if not other["banks"]
                and other["clinical_alpha"] == candidate["clinical_alpha"]
            )
            selected = {
                **state,
                "projections": {b: state["projections"][b] for b in candidate["banks"]},
                "image_train": {b: state["image_train"][b] for b in candidate["banks"]},
            }
            kernel_models[spec["name"]] = RegularizedFusionPredictor(
                selected,
                candidate,
                duals[i],
                duals[clinical_index],
                {**metadata, "fixed_base_name": spec["name"]},
            )
        models = []
        for spec in self.config["bases"]:
            if spec["kind"] == "kernel":
                model = kernel_models[spec["name"]]
            else:
                model = ClinicalTransportModel.fit(
                    records,
                    family="huber",
                    alpha=spec["alpha"],
                    huber_delta_liters=spec["huber_delta_liters"],
                    device=self.device,
                )
                self.huber_fits += 1
            models.append(model)
        self.cache[key] = models
        self.fit_receipts.append(
            {
                "training_indices": list(key),
                "training_patient_ids": [r["patient_id"] for r in records],
                "preprocessing_training_rows": len(records),
                "kernel_GPU_solves": len(candidates),
                "huber_GPU_initial_ridge_solves": 1,
            }
        )
        return models

    def predict(self, fit_indices, query_indices):
        models = self.get(fit_indices)
        records = [self.records[i] for i in query_indices]
        banks = subset_banks(self.banks, query_indices)
        columns = []
        for model in models:
            if isinstance(model, ClinicalTransportModel):
                columns.append(model.slopes(records))
            else:
                columns.append(model.slopes(records, banks)["slope_1000ml_per_year"])
        return np.column_stack(columns)

    def oof(self, indices, folds, seed):
        indices = np.asarray(indices)
        oof = np.full((len(indices), len(self.config["bases"])), np.nan)
        fold_ids = np.full(len(indices), -1)
        splits = KFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (fit, held) in enumerate(splits.split(indices)):
            oof[held] = self.predict(indices[fit].tolist(), indices[held].tolist())
            fold_ids[held] = fold
        if not np.isfinite(oof).all():
            raise ValueError("Missing inner base OOF predictions")
        return oof, fold_ids


def outer_fold(factory, train, held, config, outer_number):
    """Outer held patients are excluded from bases, stack weights and λ selection."""
    train, held = np.asarray(train), np.asarray(held)
    if set(train) & set(held):
        raise ValueError("Outer fit and held patients overlap")
    penalties, delta = config["penalties"], config["stack_huber_delta_liters"]
    count = len(penalties) + 1
    inner_errors = np.full((count, len(train)), np.nan)
    base_oof = np.full((len(train), len(config["bases"])), np.nan)
    fold_ids = np.full(len(train), -1)
    receipts = []
    meta = KFold(
        n_splits=config["meta_folds"],
        shuffle=True,
        random_state=config["seed"] + 1000 + outer_number,
    )
    for fold, (fit, test) in enumerate(meta.split(train)):
        meta_fit, meta_held = train[fit], train[test]
        own_oof, _ = factory.oof(
            meta_fit,
            config["inner_base_folds"],
            config["seed"] + 3000 + outer_number * 20 + fold,
        )
        weight_path, solver = candidate_paths(
            [factory.records[i] for i in meta_fit], own_oof, penalties, delta
        )
        query = factory.predict(meta_fit.tolist(), meta_held.tolist())
        base_oof[test] = query
        predicted = query @ weight_path.T
        inner_errors[:, test] = patient_errors(
            [factory.records[i] for i in meta_held], predicted.T
        )
        fold_ids[test] = fold
        receipts.append(
            {
                "meta_fit_indices": meta_fit.tolist(),
                "meta_held_indices": meta_held.tolist(),
                "stack_weights_from_only_meta_fit_inner_OOF": True,
                "stack_weights": weight_path.tolist(),
                "solver_receipts": solver,
            }
        )
    selector = select_path(inner_errors, fold_ids, penalties)
    final_weights, final_solver = candidate_paths(
        [factory.records[i] for i in train], base_oof, penalties, delta
    )
    base_held = factory.predict(train.tolist(), held.tolist())
    predictions = base_held @ final_weights.T
    selected = predictions[:, selector["selected_index"]]
    conservative = predictions[:, selector["one_se_index"]]
    return {
        "selector": selector,
        "primary_slopes": selected,
        "conservative_slopes": conservative,
        "all_path_slopes": predictions,
        "outer_base_slopes": base_held,
        "weights": final_weights,
        "solver_receipts": final_solver,
        "meta_receipts": receipts,
        "outer_train_indices": train.tolist(),
        "outer_held_indices": held.tolist(),
        "base_oof": base_oof,
    }


def paired_bootstrap(first, reference, seed=20261123):
    a = np.asarray([r["mae_ml"] for r in first["patient_predictions"]])
    b = np.asarray([r["mae_ml"] for r in reference["patient_predictions"]])
    difference = a - b
    rng = np.random.default_rng(seed)
    boot = difference[rng.integers(0, len(a), (5000, len(a)))].mean(1)
    return {
        "model_minus_clinical_MAE_ml": float(difference.mean()),
        "paired_patient_bootstrap_CI95_ml": np.quantile(boot, [0.025, 0.975]).tolist(),
        "draws": 5000,
        "scope": "Fixed fitted models on reused development validation",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/stacked_forecast_v2.json"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    device = config["device"]
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        raise RuntimeError("Use a CUDA GPU for the actual fixed-base fitting")
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    output, checkpoint = ROOT / config["result_dir"], ROOT / config["checkpoint_dir"]
    if output.exists() or checkpoint.exists():
        raise FileExistsError("Choose fresh stacking artifact paths")
    output.mkdir(parents=True)
    checkpoint.mkdir(parents=True)
    sources = [
        Path(__file__),
        ROOT / "src/lungct/stacked_forecast.py",
        ROOT / "src/lungct/regularized_fusion.py",
        ROOT / "src/lungct/clinical_transport.py",
        ROOT / "src/lungct/multi_encoder_fusion.py",
        ROOT / "src/lungct/prediction_support.py",
        ROOT / "scripts/train_regularized_fusion_v2.py",
    ]
    protocol = {
        "config": config,
        "config_sha256": sha(args.config),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "predeclared_before_training_and_validation": True,
        "old_test_or_calibration_outcomes_opened": False,
    }
    write(output / "protocol_lock.json", protocol)
    started = time.monotonic()
    with threadpool_limits(limits=4):
        train = read_records(
            ROOT / config["training_manifest"],
            "train",
            config["expected_training_patients"],
        )
        banks, receipts = load_banks(train, config)
        factory = BaseFactory(train, banks, config, receipts, device)
        indices = np.arange(len(train))
        oof = np.full(len(train), np.nan)
        conservative_oof = np.full(len(train), np.nan)
        fixed_path_oof = np.full((len(train), len(config["penalties"]) + 1), np.nan)
        base_oof = np.full((len(train), len(config["bases"])), np.nan)
        fold_ids = np.full(len(train), -1)
        outer_receipts = []
        splits = KFold(
            n_splits=config["outer_folds"], shuffle=True, random_state=config["seed"]
        )
        names = [b["name"] for b in config["bases"]]
        common_metadata = {
            "base_names": names,
            "bank_order": config["bank_order"],
            "bank_modalities": config["bank_modalities"],
            "encoder_revisions": {b: r["revision"] for b, r in receipts.items()},
            "feature_dimensions": config["feature_dimensions"],
            "source_receipts": receipts,
            "protocol_sha256": sha(output / "protocol_lock.json"),
            "supervised_Qwen_inputs_used": False,
        }
        for fold, (fit, held) in enumerate(splits.split(indices)):
            result = outer_fold(factory, indices[fit], indices[held], config, fold)
            oof[held], conservative_oof[held] = (
                result["primary_slopes"],
                result["conservative_slopes"],
            )
            fixed_path_oof[held], base_oof[held] = (
                result["all_path_slopes"],
                result["outer_base_slopes"],
            )
            fold_ids[held] = fold
            metadata = {
                **common_metadata,
                "training_patient_ids": [train[i]["patient_id"] for i in fit],
                "outer_held_patient_ids": [train[i]["patient_id"] for i in held],
                "selector": result["selector"],
                "role": "nested_outer_selected",
            }
            predictor = StackedForecastPredictor(
                factory.get(fit),
                names,
                result["weights"][result["selector"]["selected_index"]],
                metadata,
            )
            predictor.save(checkpoint / "nested" / f"fold_{fold}")
            encoded = {
                k: v
                for k, v in result.items()
                if k
                not in {
                    "primary_slopes",
                    "conservative_slopes",
                    "all_path_slopes",
                    "outer_base_slopes",
                    "base_oof",
                    "weights",
                }
            }
            encoded["weights"] = result["weights"].tolist()
            outer_receipts.append(encoded)
            print(
                json.dumps(
                    {
                        "event": "outer_completed",
                        "fold": fold,
                        "selector": result["selector"],
                        "elapsed_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
        errors = patient_errors(train, fixed_path_oof.T)
        selector = select_path(errors, fold_ids, config["penalties"])
        weights, solver_receipts = candidate_paths(
            train, base_oof, config["penalties"], config["stack_huber_delta_liters"]
        )
        np.savez_compressed(
            output / "training_oof.npz",
            primary=oof,
            conservative=conservative_oof,
            fixed_paths=fixed_path_oof,
            base_oof=base_oof,
            fold_ids=fold_ids,
        )
        write(output / "nested_receipts.json", outer_receipts)
        selected_weights = {
            "selected": weights[selector["selected_index"]],
            "one_se_conservative": weights[selector["one_se_index"]],
            "clinical_reference": weights[0],
            "uniform": np.full(len(names), 1 / len(names)),
        }
        models = factory.get(indices)
        write(output / "base_fit_receipts.json", factory.fit_receipts)
        final_models = {}
        for role, role_weights in selected_weights.items():
            directory = checkpoint / role
            directory.mkdir(parents=True)
            support = directory / "training_support.json"
            TrainingSupport.fit(clinical_features(train), CLINICAL_FEATURES).save(
                support
            )
            metadata = {
                **common_metadata,
                "training_patient_ids": [r["patient_id"] for r in train],
                "selector": selector,
                "role": role,
                "training_support_sha256": sha(support),
                "training_support_source_sha256": sha(
                    ROOT / "src/lungct/prediction_support.py"
                ),
            }
            final_models[role] = StackedForecastPredictor(
                models, names, role_weights, metadata
            )
            final_models[role].save(directory)
        lock = {
            "selector": selector,
            "base_names": names,
            "weight_path": weights.tolist(),
            "solver_receipts": solver_receipts,
            "role_weights": {k: v.tolist() for k, v in selected_weights.items()},
            "all_final_model_config_sha256": {
                role: sha(checkpoint / role / "model_config.json")
                for role in final_models
            },
            "validation_outcomes_not_yet_read": True,
            "nested_CV_metrics": evaluate_slopes(train, oof)["metrics"],
            "conservative_nested_CV_metrics": evaluate_slopes(train, conservative_oof)[
                "metrics"
            ],
            "elapsed_seconds_before_validation": time.monotonic() - started,
        }
        write(output / "selection_locked_before_validation.json", lock)
        locked_sha = sha(output / "selection_locked_before_validation.json")
        print(
            json.dumps(
                {
                    "event": "selection_locked_before_validation",
                    "selector": selector,
                    "sha256": locked_sha,
                }
            ),
            flush=True,
        )
        validation = read_records(
            ROOT / config["validation_manifest"],
            "validation",
            config["expected_validation_patients"],
        )
        if {r["patient_id"] for r in train} & {r["patient_id"] for r in validation}:
            raise ValueError("Fitting and validation patients overlap")
        validation_banks, validation_receipts = load_banks(validation, config)
        evaluations = {}
        for role, model in final_models.items():
            tr = evaluate_slopes(
                train, model.slopes(train, banks)["slope_1000ml_per_year"]
            )
            va = evaluate_slopes(
                validation,
                model.slopes(validation, validation_banks)["slope_1000ml_per_year"],
            )
            evaluations[role] = {"training": tr, "validation": va}
            write(output / "evaluations" / f"{role}.json", evaluations[role])
        if locked_sha != sha(output / "selection_locked_before_validation.json"):
            raise AssertionError("Selection changed after validation evaluation")
        replay = {}
        for role, model in final_models.items():
            loaded = StackedForecastPredictor.load(checkpoint / role)
            expected = model.slopes(validation, validation_banks)[
                "slope_1000ml_per_year"
            ]
            actual = loaded.slopes(validation, validation_banks)[
                "slope_1000ml_per_year"
            ]
            if not np.allclose(
                expected,
                actual,
                rtol=0,
                atol=config["replay_tolerance_liters_per_year"],
            ):
                raise AssertionError(
                    "Saved stack prediction replay exceeded FP64 tolerance"
                )
            replay[role] = {
                "within_tolerance": True,
                "bit_exact": bool(np.array_equal(expected, actual)),
                "maximum_annual_slope_difference_ml": float(
                    1000 * np.max(np.abs(expected - actual))
                ),
            }
        summary = {
            "status": "completed_three_level_patient_cross_fitted_stacking",
            "fixed_bases": config["bases"],
            "base_names": names,
            "selector": selector,
            "weights": {k: v.tolist() for k, v in selected_weights.items()},
            "nested_CV_metrics": lock["nested_CV_metrics"],
            "conservative_nested_CV_metrics": lock["conservative_nested_CV_metrics"],
            "roles": {
                role: {
                    split: result[split]["metrics"]
                    for split in ["training", "validation"]
                }
                for role, result in evaluations.items()
            },
            "paired_selected_minus_clinical": paired_bootstrap(
                evaluations["selected"]["validation"],
                evaluations["clinical_reference"]["validation"],
            ),
            "model_replay_within_tolerance": replay,
            "training_patients": len(train),
            "validation_patients": len(validation),
            "selection_lock_sha256": locked_sha,
            "hyperparameters_or_weights_selected_on_validation": False,
            "old_test_or_calibration_outcomes_opened": False,
            "supervised_Qwen_inputs_used": False,
            "pretrained_parameters_updated": 0,
            "all_fitted_subset_count": len(factory.cache),
            "actual_GPU_kernel_solves": factory.cuda_kernel_solves,
            "actual_GPU_Huber_initial_ridge_solves": factory.huber_fits,
            "actual_CPU_Huber_fits": factory.huber_fits,
            "seconds": time.monotonic() - started,
            "peak_allocated_GPU_bytes": torch.cuda.max_memory_allocated(device),
            "fresh_independent_clinical_validation": False,
        }
        write(output / "validation_feature_receipts.json", validation_receipts)
        write(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
