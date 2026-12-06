#!/usr/bin/env python3
"""Matched frozen CT heads using fixed B8/T256 Qwen inputs on the old65/29 split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from lungct.multi_encoder_fusion import (
    ARMS,
    BANK_ORDER,
    FrozenFeatureTransforms,
    MultiEncoderFusionHead,
    MultiEncoderFusionPredictor,
    clinical_features,
    nodal_basis,
    save_fusion_checkpoint,
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_records(path, split, expected):
    if split not in {"train", "validation"}:
        raise ValueError("Only original fitting and validation manifests permitted")
    records = [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip() and json.loads(line).get("task") == "fibrosis"
    ]
    ids = [str(record["patient_id"]) for record in records]
    if len(records) != expected or len(set(ids)) != len(ids):
        raise ValueError("Unexpected, duplicate or missing patient identities")
    if any(record.get("split") != split for record in records):
        raise ValueError("Manifest contains the wrong partition")
    clinical_features(records)
    for record in records:
        times = []
        for row in record["targets"]:
            week = float(row["week"])
            elapsed = (week - float(record["baseline_week"])) / 52
            outcome = float(row["fvc_ml"])
            if (
                week <= record["landmark_week"]
                or not np.isfinite([week, elapsed, outcome]).all()
                or outcome <= 0
                or not np.isclose(elapsed, row["elapsed_years"], rtol=1e-10, atol=1e-10)
            ):
                raise ValueError("Invalid future target timing or FVC")
            times.append(week)
        if not times or len(times) != len(set(times)):
            raise ValueError("Targets must be nonempty and same-week collapsed")
    return records


def load_inputs(cfg):
    train = read_records(
        ROOT / cfg["training_manifest"], "train", cfg["expected_training_patients"]
    )
    validation = read_records(
        ROOT / cfg["validation_manifest"],
        "validation",
        cfg["expected_validation_patients"],
    )
    ids = {
        "training": [r["patient_id"] for r in train],
        "validation": [r["patient_id"] for r in validation],
    }
    if set(ids["training"]) & set(ids["validation"]):
        raise ValueError("Training and validation patients overlap")
    cache_root = ROOT / cfg["common_cache_dir"]
    receipt = json.loads((cache_root / "receipt.json").read_text())
    if receipt.get("input_protocol") != cfg["expected_input_protocol"]:
        raise ValueError("Only the fixed B8/T256 v3 input protocol is permitted")
    if (
        sha256(ROOT / cfg["input_protocol_source_path"])
        != receipt["input_protocol_source_sha256"]
    ):
        raise ValueError("Fixed-layout input protocol source changed")
    if (
        sha256(ROOT / "src/lungct/flexible_trajectory_v2.py")
        != receipt["input_intake_source_sha256"]
    ):
        raise ValueError("Baseline intake source changed")
    if not all(
        receipt.get(key, False)
        for key in (
            "features_path_forced_none_before_encoding",
            "ct_present_explicitly_false",
            "training_ct_present_all_false",
            "validation_ct_present_all_false",
        )
    ):
        raise ValueError("Common Qwen cache must use CT-absent baseline inputs")
    cache = {}
    for split in ("training", "validation"):
        if receipt[f"{split}_patient_ids"] != ids[split]:
            raise ValueError("Common Qwen cache patient order mismatch")
        path = cache_root / f"frozen_{split}_cache.npz"
        if sha256(path) != receipt[f"{split}_cache_sha256"]:
            raise ValueError("Common Qwen cache SHA mismatch")
        with np.load(path, allow_pickle=False) as data:
            if "ct_present_used" not in data.files or data["ct_present_used"].any():
                raise ValueError("Common Qwen cache contains an image-conditioned row")
            cache[split] = {k: np.asarray(data[k]) for k in ("features", "base_slope")}
        if cache[split]["features"].shape != (len(ids[split]), 2080):
            raise ValueError("Common Qwen feature shape mismatch")
        if cache[split]["base_slope"].shape != (len(ids[split]),):
            raise ValueError("Common Qwen base-slope shape mismatch")
        if any(not np.isfinite(v).all() for v in cache[split].values()):
            raise ValueError("Nonfinite common Qwen cache")
    records = {"training": train, "validation": validation}
    banks = {"training": {}, "validation": {}}
    safety = {"common_cache_receipt": receipt, "banks": {}}
    for bank in BANK_ORDER:
        manifest_path = ROOT / cfg["feature_manifests"][bank]
        manifest = json.loads(manifest_path.read_text())
        indexed = {}
        for row in manifest["records"]:
            key = row["patient_id"]
            if key in indexed:
                raise ValueError(f"Duplicate bank patient {bank}: {key}")
            indexed[key] = row
        checked = []
        for split in records:
            rows = []
            for patient in ids[split]:
                record = indexed.get(patient)
                if record is None:
                    raise ValueError(
                        "Matched experiment requires all four banks for all94"
                    )
                path = ROOT / record["features_path"]
                actual_sha = sha256(path)
                expected_sha = record.get(
                    "features_sha256", record.get("feature_sha256")
                )
                if actual_sha != expected_sha:
                    raise ValueError(f"Frozen bank checksum mismatch: {path}")
                values = np.asarray(
                    np.load(path, allow_pickle=False), dtype=np.float32
                ).reshape(-1)
                if (
                    values.shape != (cfg["feature_dimensions"][bank],)
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Invalid image-only feature array: {path}")
                rows.append(values)
                checked.append(
                    {
                        "patient_id": patient,
                        "split": split,
                        "features_path": str(path.relative_to(ROOT)),
                        "sha256": actual_sha,
                    }
                )
            banks[split][bank] = np.stack(rows)
        safety["banks"][bank] = {
            "manifest_path": str(manifest_path.relative_to(ROOT)),
            "manifest_sha256": sha256(manifest_path),
            "model": manifest.get(
                "repo",
                manifest.get("model", manifest.get("provenance", {}).get("repo_id")),
            ),
            "revision": manifest.get(
                "revision", manifest.get("provenance", {}).get("revision")
            ),
            "feature_dimension": cfg["feature_dimensions"][bank],
            "selected_image_arrays": checked,
            "outcomes_as_features": False,
            "metadata_as_features": False,
        }
    safety.update(
        {
            "training_patient_ids": ids["training"],
            "validation_patient_ids": ids["validation"],
            "splits_disjoint": True,
            "validation_is_reused_old_validation": True,
            "test_or_calibration_manifests_opened": False,
            "allowed_outcome_manifest_paths": [
                cfg["training_manifest"],
                cfg["validation_manifest"],
            ],
            "outcome_manifest_sha256": {
                key: sha256(ROOT / cfg[key])
                for key in ("training_manifest", "validation_manifest")
            },
            "common_cache_file_sha256": {
                split: sha256(cache_root / f"frozen_{split}_cache.npz")
                for split in records
            },
            "all_transformation_fit_patients": ids["training"],
            "validation_used_for_scalers_pca_or_gradients": False,
            "pretrained_encoder_weights_updated": False,
        }
    )
    return records, cache, banks, safety


def target_arrays(records, knots):
    width = max(len(row["targets"]) for row in records)
    times = np.zeros((len(records), width), np.float32)
    outcome = np.zeros_like(times)
    mask = np.zeros_like(times)
    for i, record in enumerate(records):
        for j, row in enumerate(record["targets"]):
            times[i, j] = (row["week"] - record["baseline_week"]) / 52
            outcome[i, j] = (row["fvc_ml"] - record["baseline_fvc_ml"]) / 1000
            mask[i, j] = 1
    return {
        "times": times,
        "outcome_change_liters": outcome,
        "mask": mask,
        "basis": nodal_basis(times, knots).astype(np.float32),
    }


def evaluate_predictions(records, prediction):
    patients, visits = [], []
    for i, record in enumerate(records):
        targets = record["targets"]
        predicted = np.asarray(prediction[i, : len(targets)], dtype=np.float64)
        observed = np.asarray([row["fvc_ml"] for row in targets], dtype=np.float64)
        error = predicted - observed
        patients.append(
            {
                "patient_id": record["patient_id"],
                "mae_ml": float(np.abs(error).mean()),
                "mse_ml2": float(np.square(error).mean()),
                "mean_error_ml": float(error.mean()),
                "visits": len(targets),
            }
        )
        for target, forecast, residual in zip(targets, predicted, error, strict=True):
            visits.append(
                {
                    "patient_id": record["patient_id"],
                    "target_week": target["week"],
                    "elapsed_years": (target["week"] - record["baseline_week"]) / 52,
                    "observed_fvc_ml": target["fvc_ml"],
                    "predicted_fvc_ml": float(forecast),
                    "error_ml": float(residual),
                }
            )
    metrics = {
        "patient_weighted_mae_ml": float(np.mean([r["mae_ml"] for r in patients])),
        "patient_weighted_rmse_ml": float(
            np.sqrt(np.mean([r["mse_ml2"] for r in patients]))
        ),
        "patients": len(patients),
        "visits": len(visits),
    }
    return {
        "metrics": metrics,
        "patient_predictions": patients,
        "visit_predictions": visits,
    }


def prepare(cfg):
    output = ROOT / cfg["result_dir"]
    output.mkdir(parents=True, exist_ok=True)
    records, cache, banks, safety = load_inputs(cfg)
    transforms = FrozenFeatureTransforms.fit(
        records["training"],
        cache["training"]["features"],
        banks["training"],
        cfg["pca_components"],
    )
    transforms.save(output / "transforms.npz")
    arrays = {}
    for split in records:
        target = target_arrays(records[split], cfg["knots"])
        for key, value in target.items():
            arrays[f"{split}__{key}"] = value
        arrays[f"{split}__base_slope"] = cache[split]["base_slope"]
        for arm in cfg["arms"]:
            design, mask = transforms.transform(
                records[split], cache[split]["features"], banks[split], ARMS[arm]
            )
            arrays[f"{split}__{arm}__design"] = design
            arrays[f"{split}__{arm}__availability"] = mask
    np.savez_compressed(output / "prepared_inputs.npz", **arrays)
    write_json(output / "records.json", records)
    safety["transforms_sha256"] = sha256(output / "transforms.npz")
    safety["input_dimension"] = transforms.input_dimension
    safety["pca_components_per_encoder"] = cfg["pca_components"]
    safety["projection_fit_rule"] = (
        "StandardScaler, randomized PCA(seed1729), and PCA score scaling fitted on65 training patients only; saved input variance and PCA loadings"
    )
    safety["slot_order"] = [
        "clinical9",
        "common_missing_CT_Qwen8",
        "NV8",
        "GLINT8",
        "DALE2S8",
        "RadFinder8",
        "four_availability_flags",
    ]
    write_json(output / "safety_receipt.json", safety)
    
    from fit_shared_fvc_baseline import fit_coefficients

    clinical = clinical_features(records["training"])
    mean, scale = clinical.mean(0), clinical.std(0)
    scale = np.where(scale > 1e-8, scale, 1)
    design = np.column_stack([(clinical - mean) / scale, np.ones(len(clinical))])
    coefficients, effective_df = fit_coefficients(
        design, records["training"], cfg["ridge_alpha"]
    )
    control = {
        "ridge_alpha": cfg["ridge_alpha"],
        "training_only": True,
        "effective_df": effective_df,
        "clinical_features": 9,
        "model_parameters": 10,
        "splits": {},
    }
    for split, rows in records.items():
        x = np.column_stack(
            [(clinical_features(rows) - mean) / scale, np.ones(len(rows))]
        )
        slope = x @ coefficients
        times = arrays[f"{split}__times"]
        baseline = np.asarray([r["baseline_fvc_ml"] for r in rows])
        control["splits"][split] = evaluate_predictions(
            rows, baseline[:, None] + 1000 * slope[:, None] * times
        )
    write_json(output / "ridge_clinical_control.json", control)
    print(
        json.dumps(
            {
                "status": "prepared",
                "slots": transforms.input_dimension,
                "training": len(records["training"]),
                "validation": len(records["validation"]),
            }
        ),
        flush=True,
    )


def train_worker(cfg, arm, seed, device):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("This benchmark requires actual GPU updates")
    torch.cuda.set_device(torch.device(device))
    result_root = ROOT / cfg["result_dir"]
    output = result_root / arm / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((result_root / "records.json").read_text())
    safety = json.loads((result_root / "safety_receipt.json").read_text())
    transforms = FrozenFeatureTransforms.load(result_root / "transforms.npz")
    with np.load(result_root / "prepared_inputs.npz", allow_pickle=False) as saved:
        data = {}
        for split in records:
            keys = ("times", "outcome_change_liters", "mask", "basis", "base_slope")
            data[split] = {
                key: torch.as_tensor(saved[f"{split}__{key}"], device=device)
                for key in keys
            }
            data[split]["design"] = torch.as_tensor(
                saved[f"{split}__{arm}__design"], device=device
            )
            data[split]["availability"] = np.asarray(
                saved[f"{split}__{arm}__availability"]
            )
    head = MultiEncoderFusionHead(
        transforms.input_dimension, cfg["hidden"], cfg["max_correction_liters"]
    ).to(device)
    initial_sha = hashlib.sha256(
        b"".join(t.detach().cpu().numpy().tobytes() for t in head.state_dict().values())
    ).hexdigest()
    initial_parameters = {
        key: value.detach().clone() for key, value in head.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    config = {
        "arm": arm,
        "seed": seed,
        "active_banks": ARMS[arm],
        "input_dimension": transforms.input_dimension,
        "hidden": cfg["hidden"],
        "knots": cfg["knots"],
        "max_correction_liters": cfg["max_correction_liters"],
        "training_patients": 65,
        "validation_patients": 29,
        "common_parent": safety["common_cache_receipt"],
        "model_type": "multi_encoder_fusion_fixed_layout_v2",
        "input_protocol_source_path": cfg["input_protocol_source_path"],
        "encoding_batch_size": cfg["encoding_batch_size"],
        "encoding_text_length": cfg["encoding_text_length"],
        "encoder_revisions": {
            bank: safety["banks"][bank]["revision"] for bank in BANK_ORDER
        },
        "feature_dimensions": cfg["feature_dimensions"],
        **{
            key: safety["common_cache_receipt"][key]
            for key in (
                "parent_checkpoint",
                "parent_checkpoint_sha256",
                "input_protocol",
                "input_protocol_source_sha256",
                "input_intake_source_sha256",
            )
        },
        "all_ct_absent_for_qwen": True,
        "pretrained_encoder_trainable_parameters": 0,
        "shared_copd_decision_head": "Unchanged frozen parent; fibrosis adapter only",
        "scope": cfg["scope"],
        "modality_dropout": cfg["modality_dropout"],
        "missing_bank_policy": "Explicitly supplied arrays only; whole-row NaN or absent bank marks missing. Training zeros both image slots and availability mask with independent per-patient/per-bank dropout.",
        "source_config": cfg,
    }
    checkpoint_root = ROOT / cfg["checkpoint_dir"] / arm / f"seed_{seed}"
    best_fit, best_validation = float("inf"), float("inf")
    curve = []
    started = time.monotonic()
    dropout_counts = np.zeros(len(BANK_ORDER), dtype=np.int64)

    def get_prediction(split, apply_dropout=False):
        values = data[split]
        design = values["design"]
        if apply_dropout:
            
            dropped = (
                torch.rand((len(design), len(BANK_ORDER)), device=device)
                < cfg["modality_dropout"]
            )
            design = design.clone()
            image_start = 9 + cfg["pca_components"]
            mask_start = image_start + len(BANK_ORDER) * cfg["pca_components"]
            for bank_index, bank in enumerate(BANK_ORDER):
                if bank in ARMS[arm]:
                    active = dropped[:, bank_index]
                    first = image_start + bank_index * cfg["pca_components"]
                    design[active, first : first + cfg["pca_components"]] = 0
                    design[active, mask_start + bank_index] = 0
                    dropout_counts[bank_index] += int(active.sum())
        coefficients = head(design)
        changes = values["base_slope"][:, None] * values["times"] + (
            coefficients[:, None] * values["basis"]
        ).sum(-1)
        errors = changes - values["outcome_change_liters"]
        per_patient_mse = (errors.square() * values["mask"]).sum(1) / values[
            "mask"
        ].sum(1)
        per_patient_mae = (errors.abs() * values["mask"]).sum(1) / values["mask"].sum(1)
        return coefficients, changes, per_patient_mse.mean(), per_patient_mae.mean()

    for step in range(1, cfg["updates"] + 1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        _, _, loss, _ = get_prediction("training", apply_dropout=True)
        loss.backward()
        optimizer.step()
        if step % cfg["evaluation_interval"] == 0 or step == cfg["updates"]:
            head.eval()
            with torch.no_grad():
                _, _, train_loss, train_mae = get_prediction("training")
                _, _, validation_loss, validation_mae = get_prediction("validation")
            row = {
                "step": step,
                "training_mse_liters2": float(train_loss),
                "training_patient_mae_ml": float(train_mae) * 1000,
                "validation_mse_liters2": float(validation_loss),
                "validation_patient_mae_ml": float(validation_mae) * 1000,
            }
            curve.append(row)
            for criterion, value, previous in (
                ("best_training", row["training_mse_liters2"], best_fit),
                (
                    "best_validation_exploratory",
                    row["validation_patient_mae_ml"],
                    best_validation,
                ),
            ):
                if value < previous:
                    checkpoint_config = {
                        **config,
                        "selected_step": step,
                        "selection": criterion,
                        "metrics_at_selection": row,
                    }
                    save_fusion_checkpoint(
                        checkpoint_root / criterion, head, transforms, checkpoint_config
                    )
                    if criterion == "best_training":
                        best_fit = value
                    else:
                        best_validation = value
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    save_fusion_checkpoint(
        checkpoint_root / "fixed_final",
        head,
        transforms,
        {
            **config,
            "selected_step": cfg["updates"],
            "selection": "prespecified_fixed_updates",
            "metrics_at_selection": curve[-1],
        },
    )
    write_json(output / "learning_curve.json", curve)
    parameter_delta = (
        sum(
            float((value.detach() - initial_parameters[key]).square().sum())
            for key, value in head.state_dict().items()
        )
        ** 0.5
    )
    summary = {
        "arm": arm,
        "seed": seed,
        "updates": cfg["updates"],
        "actual_gpu_updates": cfg["updates"],
        "device": device,
        "gpu_name": torch.cuda.get_device_name(torch.device(device)),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seconds": seconds,
        "trainable_head_parameters": sum(p.numel() for p in head.parameters()),
        "frozen_pretrained_parameter_updates": 0,
        "head_parameter_l2_change": parameter_delta,
        "modality_dropout": cfg["modality_dropout"],
        "active_bank_dropped_patient_updates": dict(
            zip(BANK_ORDER, dropout_counts.tolist(), strict=True)
        ),
        "initial_weights_sha256": initial_sha,
        "transforms_sha256": safety["transforms_sha256"],
        "source_safety_receipt_sha256": sha256(result_root / "safety_receipt.json"),
        "selections": {},
    }
    for selection in ("fixed_final", "best_training", "best_validation_exploratory"):
        path = checkpoint_root / selection
        loaded = MultiEncoderFusionPredictor.load(path, device)
        head.load_state_dict(loaded.head.state_dict())
        head.eval()
        selection_results = {
            "step": loaded.config["selected_step"],
            "checkpoint": str(path.relative_to(ROOT)),
            "splits": {},
        }
        for split, rows in records.items():
            with torch.no_grad():
                coefficients, changes, _, _ = get_prediction(split)
            baseline = np.asarray([r["baseline_fvc_ml"] for r in rows])
            prediction = baseline[:, None] + 1000 * changes.detach().cpu().numpy()
            evaluated = evaluate_predictions(rows, prediction)
            for row, coefficient, availability in zip(
                evaluated["patient_predictions"],
                coefficients.cpu().numpy(),
                data[split]["availability"],
                strict=True,
            ):
                row["nodal_deviations_liters"] = coefficient.tolist()
                row["availability_mask"] = availability.tolist()
            selection_results["splits"][split] = evaluated
        summary["selections"][selection] = selection_results
    if summary["head_parameter_l2_change"] <= 0:
        raise ValueError("GPU optimization did not change head parameters")
    write_json(output / "results.json", summary)
    print(
        json.dumps(
            {
                "arm": arm,
                "seed": seed,
                "seconds": seconds,
                "fixed": summary["selections"]["fixed_final"]["splits"]["validation"][
                    "metrics"
                ],
            }
        ),
        flush=True,
    )


def aggregate(cfg):
    output = ROOT / cfg["result_dir"]
    models = [
        json.loads((output / arm / f"seed_{seed}" / "results.json").read_text())
        for arm in cfg["arms"]
        for seed in cfg["seeds"]
    ]
    rows = []
    for arm in cfg["arms"]:
        arm_models = [m for m in models if m["arm"] == arm]
        if (
            len(
                {
                    m["initial_weights_sha256"]
                    for m in models
                    if m["seed"] == cfg["seeds"][0]
                }
            )
            != 1
        ):
            raise ValueError(
                "Matched arms must start from exactly the same weights per seed"
            )
        for selection in (
            "fixed_final",
            "best_training",
            "best_validation_exploratory",
        ):
            row = {
                "arm": arm,
                "selection": selection,
                "seeds": len(arm_models),
                "head_parameters": arm_models[0]["trainable_head_parameters"],
            }
            for split in ("training", "validation"):
                values = np.asarray(
                    [
                        m["selections"][selection]["splits"][split]["metrics"][
                            "patient_weighted_mae_ml"
                        ]
                        for m in arm_models
                    ]
                )
                row[f"{split}_mae_mean_ml"] = float(values.mean())
                row[f"{split}_mae_sd_ml"] = float(values.std(ddof=1))
            rows.append(row)
    ridge = json.loads((output / "ridge_clinical_control.json").read_text())
    report = {
        "status": "completed_actual_gpu_training",
        "scope": cfg["scope"],
        "primary": "Prespecified fixed2000 updates; training-loss-selected checkpoint provided separately",
        "exploratory": "Best-validation checkpoint selected from100 evaluations on29 repeatedly used original validation patients",
        "fresh_independent_validation": False,
        "new_clinical_claim": False,
        "all_pretrained_weights_frozen": True,
        "common_missing_CT_Qwen_clinical_prior": True,
        "actual_gpu_updates_total": sum(m["actual_gpu_updates"] for m in models),
        "physical_visible_devices_used": sorted(
            {str(m["visible_devices"]) for m in models}
        ),
        "arms": rows,
        "clinical_ridge_control": {
            split: ridge["splits"][split]["metrics"]
            for split in ("training", "validation")
        },
        "matched_seed_initial_weights": {
            str(seed): sorted(
                {m["initial_weights_sha256"] for m in models if m["seed"] == seed}
            )
            for seed in cfg["seeds"]
        },
    }
    
    paired = {}
    reference = [m for m in models if m["arm"] == "clinical_qwen"]
    for arm in cfg["arms"]:
        if arm == "clinical_qwen":
            continue
        deltas = []
        patient_ids = []
        for i, row in enumerate(
            reference[0]["selections"]["fixed_final"]["splits"]["validation"][
                "patient_predictions"
            ]
        ):
            patient_ids.append(row["patient_id"])
            baseline = np.mean(
                [
                    m["selections"]["fixed_final"]["splits"]["validation"][
                        "patient_predictions"
                    ][i]["mae_ml"]
                    for m in reference
                ]
            )
            candidate = np.mean(
                [
                    m["selections"]["fixed_final"]["splits"]["validation"][
                        "patient_predictions"
                    ][i]["mae_ml"]
                    for m in models
                    if m["arm"] == arm
                ]
            )
            deltas.append(float(candidate - baseline))
        paired[arm] = {
            "difference": "candidate minus clinical_Qwen MAE; negative favors candidate",
            "mean_paired_difference_ml": float(np.mean(deltas)),
            "patients_improved": int((np.asarray(deltas) < 0).sum()),
            "patients": len(deltas),
            "patient_ids": patient_ids,
            "individual_differences_ml": deltas,
            "inference": "Descriptive repeated-validation comparisons, no independence or multiple-search-adjusted significance claim",
        }
    report["paired_fixed_step_comparisons"] = paired
    write_json(output / "summary.json", report)
    with (output / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": report["status"], "arms": rows}), flush=True)


def run_all(cfg, config_path, gpus):
    prepare(cfg)
    jobs = [(arm, seed) for seed in cfg["seeds"] for arm in cfg["arms"]]

    def run_partition(index, gpu):
        for job_index in range(index, len(jobs), len(gpus)):
            arm, seed = jobs[job_index]
            log = ROOT / cfg["result_dir"] / f"{arm}_seed{seed}.log"
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            }
            with log.open("w") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--config",
                        str(config_path),
                        "--mode",
                        "worker",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--device",
                        "cuda:0",
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print(json.dumps({"completed": arm, "seed": seed, "gpu": gpu}), flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [
            pool.submit(run_partition, index, gpu) for index, gpu in enumerate(gpus)
        ]
        for future in as_completed(futures):
            future.result()
    aggregate(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/multi_encoder_fusion_v2.json"
    )
    parser.add_argument(
        "--mode", choices=("run", "prepare", "worker", "aggregate"), default="run"
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6")
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    with threadpool_limits(limits=2):
        if args.mode == "prepare":
            prepare(cfg)
        elif args.mode == "worker":
            if args.arm is None or args.seed is None:
                parser.error("Worker requires --arm and --seed")
            train_worker(cfg, args.arm, args.seed, args.device)
        elif args.mode == "aggregate":
            aggregate(cfg)
        else:
            run_all(
                cfg,
                args.config.resolve(),
                [int(value) for value in args.gpus.split(",")],
            )


if __name__ == "__main__":
    main()
