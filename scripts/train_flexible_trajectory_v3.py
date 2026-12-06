#!/usr/bin/env python3
"""Eight-GPU curve-head adaptation on once-cached frozen Qwen representations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from train_shared_lung_continued import (
    ROOT,
    balanced_batches,
    checkpoint_files,
    file_sha,
    save,
    training_persistence_scale,
    validate_records,
)

sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import load_fusion_model
from lungct.flexible_trajectory_v3 import (
    ENCODING_LAYOUT,
    FlexibleTrajectoryModel,
    encode_curve_records,
    save_flexible_model,
)


def parameter_hash(module):
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        digest.update(name.encode())
        digest.update(
            parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )
    return digest.hexdigest()


def curve_basis_numpy(elapsed, knots):
    elapsed = np.asarray(elapsed, dtype=np.float64)
    nodes = np.r_[0.0, np.asarray(knots, float)]
    values = np.vstack([np.zeros(len(knots)), np.eye(len(knots))])
    return np.stack(
        [np.interp(elapsed, nodes, values[:, j]) for j in range(len(knots))], axis=-1
    )


def analytic_training_floors(
    records, source_slopes, knots, correction_bound_liters=2.0
):
    """Per-patient training-outcome oracles; never deployable validation estimates."""
    from scipy.optimize import lsq_linear

    groups = []
    for row, slope in zip(records, source_slopes, strict=True):
        if row["task"] != "fibrosis":
            continue
        t = np.asarray([target["elapsed_years"] for target in row["targets"]])
        y = np.asarray([target["fvc_ml"] for target in row["targets"]])
        change = (y - row["baseline_fvc_ml"]) / 1000
        design = curve_basis_numpy(t, knots)
        coefficients = np.linalg.lstsq(design, change - slope * t, rcond=None)[0]
        bounded = lsq_linear(
            design,
            change - slope * t,
            bounds=(-correction_bound_liters, correction_bound_liters),
            tol=1e-12,
        )
        if not bounded.success:
            raise ValueError("Bounded training-curve oracle failed to converge")
        linear_slope = float(t @ change / (t @ t))
        linear_error = 1000 * (t * linear_slope - change)
        curve_error = 1000 * (slope * t + design @ coefficients - change)
        bounded_error = 1000 * (slope * t + design @ bounded.x - change)
        groups.append(
            {
                "patient_id": row["patient_id"],
                "visits": len(t),
                "design_rank": int(np.linalg.matrix_rank(design)),
                "linear_mse_ml2": float(np.mean(linear_error**2)),
                "curve_mse_ml2": float(np.mean(curve_error**2)),
                "curve_mae_ml": float(np.mean(np.abs(curve_error))),
                "bounded_curve_mse_ml2": float(np.mean(bounded_error**2)),
                "bounded_curve_mae_ml": float(np.mean(np.abs(bounded_error))),
                "linear_slope_1000ml": linear_slope,
                "unbounded_curve_residual_levels_liters": coefficients.tolist(),
                "bounded_curve_residual_levels_liters": bounded.x.tolist(),
            }
        )
    return {
        "scope": "Training-outcome UNBOUNDED nodal-residual least-squares oracle per patient against frozen source slope; not a predictor, bounded-model score or independent validation",
        "patients": len(groups),
        "knots_years": list(knots),
        "linear_patient_rmse_floor_ml": float(
            np.sqrt(np.mean([g["linear_mse_ml2"] for g in groups]))
        ),
        "curve_patient_rmse_floor_ml": float(
            np.sqrt(np.mean([g["curve_mse_ml2"] for g in groups]))
        ),
        "curve_patient_mae_at_MSE_optimum_ml": float(
            np.mean([g["curve_mae_ml"] for g in groups])
        ),
        "bounded_correction_liters": correction_bound_liters,
        "bounded_curve_patient_rmse_floor_ml": float(
            np.sqrt(np.mean([g["bounded_curve_mse_ml2"] for g in groups]))
        ),
        "bounded_curve_patient_mae_at_MSE_optimum_ml": float(
            np.mean([g["bounded_curve_mae_ml"] for g in groups])
        ),
        "per_patient": groups,
    }


def collect_encoding(model, tokenizer, records, rank, world, device, cfg):
    """The shared frozen transformer runs once per input, not every fit step."""
    local = encode_curve_records(
        model,
        tokenizer,
        records[rank::world],
        batch_size=cfg["encoding_batch_size"],
        max_tokens=cfg["max_tokens"],
        device=device,
        root=ROOT,
    )
    all_parts = [None] * world
    dist.all_gather_object(all_parts, local)
    by_id = {record["patient_id"]: record for part in all_parts for record in part}
    if len(by_id) != len(records):
        raise ValueError("Frozen encoding lost/duplicated patient IDs")
    ordered = [by_id[r["patient_id"]] for r in records]
    cache = {
        "features": np.stack(
            [np.r_[e["query_hidden"], e["numeric_features"]] for e in ordered]
        ).astype(np.float32),
        "base_slope": np.asarray([e["base_slope"] for e in ordered], np.float32),
        "copd_logit": np.asarray([e["copd_logit"] for e in ordered], np.float32),
        "ct_present_used": np.asarray(
            [e["ct_present_used"] for e in ordered], dtype=bool
        ),
    }
    if cache["features"].shape != (len(records), 2080) or any(
        not np.isfinite(v).all() for v in cache.values()
    ):
        raise ValueError(
            "Frozen patient representations must be finite and match2080features"
        )
    return cache


def targets_for_records(records, knots, device):
    count = max(1, max(len(r.get("targets", [])) for r in records))
    n = len(records)
    times = np.zeros((n, count), np.float32)
    observed = np.zeros_like(times)
    mask = np.zeros_like(times)
    for i, row in enumerate(records):
        for j, target in enumerate(row.get("targets", [])):
            times[i, j] = target["elapsed_years"]
            observed[i, j] = target["fvc_ml"]
            mask[i, j] = 1
    basis = curve_basis_numpy(times, knots).astype(np.float32)
    return {
        "times": torch.from_numpy(times).to(device),
        "observed": torch.from_numpy(observed).to(device),
        "mask": torch.from_numpy(mask).to(device),
        "basis": torch.from_numpy(basis).to(device),
        "baseline": torch.tensor(
            [r.get("baseline_fvc_ml", 0) for r in records],
            device=device,
            dtype=torch.float32,
        ),
        "fibrosis": torch.tensor(
            [r["task"] == "fibrosis" for r in records], device=device
        ),
        "labels": torch.tensor(
            [r.get("label", 0) for r in records], device=device, dtype=torch.float32
        ),
    }


def evaluate_head(head, cache, targets, records, cfg, epoch, path):
    """Deterministic full-cohort evaluation; rank zero writes predictions."""
    head.eval()
    with torch.no_grad():
        coefficients = cfg["max_correction_liters"] * torch.tanh(
            head(cache["features"]).float()
        )
        predicted = targets["baseline"][:, None] + 1000 * (
            cache["base_slope"][:, None] * targets["times"]
            + (coefficients[:, None, :] * targets["basis"]).sum(-1)
        )
        errors = predicted - targets["observed"]
        denominator = targets["mask"].sum(1).clamp(min=1)
        patient_mse = (errors.square() * targets["mask"]).sum(1) / denominator
        patient_mae = (errors.abs() * targets["mask"]).sum(1) / denominator
        f = targets["fibrosis"]
        fvc_mse = float(patient_mse[f].mean())
        fvc_mae = float(patient_mae[f].mean())
        logits = cache["copd_logit"][~f]
        labels = targets["labels"][~f]
        bce = float(
            torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        )
        y = labels.cpu().numpy()
        scores = logits.cpu().numpy()
        metrics = {
            "epoch": epoch,
            "joint_selection_score": 0.5
            * (fvc_mse / cfg["fvc_scale_ml"] ** 2 + bce / cfg["copd_loss_scale"]),
            "fibrosis_patient_mse_normalized": fvc_mse / 1000**2,
            "fibrosis_mse_loss_scaled": fvc_mse / cfg["fvc_scale_ml"] ** 2,
            "fibrosis_patient_rmse_ml": math.sqrt(fvc_mse),
            "fibrosis_patient_mae_ml": fvc_mae,
            "fibrosis_patients": int(f.sum()),
            "copd_bce": bce,
            "copd_bce_loss_scaled": bce / cfg["copd_loss_scale"],
            "copd_patients": len(y),
            "copd_auroc": float(roc_auc_score(y, scores)),
            "copd_average_precision": float(average_precision_score(y, scores)),
            "copd_accuracy_05": float(np.mean((scores >= 0) == y)),
        }
        if path is not None:
            rows = []
            for i, record in enumerate(records):
                row = {"patient_id": record["patient_id"], "task": record["task"]}
                if record["task"] == "fibrosis":
                    row.update(
                        parent_slope_1000ml=float(cache["base_slope"][i]),
                        curve_coefficients_1000ml=coefficients[i].cpu().tolist(),
                        patient_mse_normalized=float(patient_mse[i]) / 1000**2,
                        patient_mae_ml=float(patient_mae[i]),
                        predictions=[
                            {
                                "week": t["week"],
                                "elapsed_years": t["elapsed_years"],
                                "mean_fvc_ml": float(predicted[i, j]),
                                "target_fvc_ml": t["fvc_ml"],
                            }
                            for j, t in enumerate(record["targets"])
                        ],
                    )
                else:
                    row.update(
                        copd_logit=float(cache["copd_logit"][i]),
                        label=int(record["label"]),
                    )
                rows.append(row)
            path.write_text(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
            )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/flexible_trajectory_v3.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get("early_stopping_patience"):
        raise ValueError("This capacity experiment completes its full schedule")
    rank, world, local = (
        int(os.environ.get(k, d))
        for k, d in [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)]
    )
    torch.set_num_threads(8)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    random.seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)
    torch.manual_seed(cfg["seed"])
    output, checkpoint = (ROOT / cfg[k] for k in ["output_dir", "checkpoint_dir"])
    source = (ROOT / cfg["source_checkpoint"]).resolve()
    source_hashes = checkpoint_files(source)
    try:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            checkpoint.mkdir(parents=True, exist_ok=True)
            if (output / "locked_config.json").exists():
                raise FileExistsError("Choose fresh curve-training paths")
            for split in ["train_eval", "validation_eval"]:
                (output / split).mkdir()
            save(output / "locked_config.json", cfg)
        dist.barrier()
        for relative, expected in cfg.get("pinned_input_sha256", {}).items():
            if file_sha(ROOT / relative) != expected:
                raise ValueError(f"Pinned training input changed: {relative}")
        train_path, val_path = (
            ROOT / cfg[k] for k in ["train_jsonl", "validation_jsonl"]
        )
        train = [
            json.loads(s) for s in train_path.read_text().splitlines() if s.strip()
        ]
        validation = [
            json.loads(s) for s in val_path.read_text().splitlines() if s.strip()
        ]
        audit = validate_records(train, validation)
        cfg["fvc_scale_ml"] = training_persistence_scale(train)
        parent = load_fusion_model(source, device=device).eval()
        parent.requires_grad_(False)
        model = FlexibleTrajectoryModel(
            parent,
            knots=tuple(cfg["knots_years"]),
            curve_hidden=cfg["curve_hidden"],
            max_correction_liters=cfg["max_correction_liters"],
        ).to(device)
        parent_before = parameter_hash(parent)
        head_before = parameter_hash(model.curve_head)
        from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / cfg["model_dir"], local_files_only=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        started = time.monotonic()
        caches = {
            split: collect_encoding(model, tokenizer, rows, rank, world, device, cfg)
            for split, rows in [("training", train), ("validation", validation)]
        }
        common_caches = {}
        if cfg.get("common_missing_ct_output_dir"):
            for split, rows in [("training", train), ("validation", validation)]:
                missing_ct_rows = [
                    copy.deepcopy(row)
                    for row in rows
                    if row["task"] == "fibrosis"
                    and row.get("source") != "GEO_GSE132607"
                ]
                for row in missing_ct_rows:
                    row["features_path"] = None
                    row.pop("features_sha256", None)
                common_caches[split] = {
                    **collect_encoding(
                        model, tokenizer, missing_ct_rows, rank, world, device, cfg
                    ),
                    "patient_ids": np.array(
                        [row["patient_id"] for row in missing_ct_rows]
                    ),
                }
                if common_caches[split]["ct_present_used"].any():
                    raise AssertionError("Common clinical cache must not contain CT")
        cache_seconds = time.monotonic() - started
        if rank == 0:
            print(
                json.dumps(
                    {
                        "event": "frozen_parent_encoding_complete",
                        "seconds": cache_seconds,
                        "training_records": len(train),
                        "validation_records": len(validation),
                        "remaining_training": "small curve head only on cached features",
                    }
                ),
                flush=True,
            )
        tensors = {
            split: {k: torch.from_numpy(v).to(device) for k, v in data.items()}
            for split, data in caches.items()
        }
        targetsets = {
            split: targets_for_records(rows, cfg["knots_years"], device)
            for split, rows in [("training", train), ("validation", validation)]
        }
        if rank == 0:
            if common_caches:
                common_output = ROOT / cfg["common_missing_ct_output_dir"]
                common_output.mkdir(parents=True, exist_ok=False)
                for split, data in common_caches.items():
                    np.savez_compressed(
                        common_output / f"frozen_{split}_cache.npz", **data
                    )
                save(
                    common_output / "missing_ct_cache_receipt.json",
                    {
                        "input_protocol": cfg["input_protocol"],
                        "encoding_layout": ENCODING_LAYOUT,
                        "input_protocol_source_sha256": file_sha(
                            ROOT / "src/lungct/flexible_trajectory_v3.py"
                        ),
                        "input_intake_source_sha256": file_sha(
                            ROOT / "src/lungct/flexible_trajectory_v2.py"
                        ),
                        "parent_checkpoint": str(source),
                        "parent_checkpoint_sha256": source_hashes,
                        "source_splits_sha256": {
                            "training": file_sha(train_path),
                            "validation": file_sha(val_path),
                        },
                        "rows": {
                            split: len(cache["patient_ids"])
                            for split, cache in common_caches.items()
                        },
                        "features_path_forced_none_before_encoding": True,
                        "features_sha256_removed_before_encoding": True,
                        "ct_present_explicitly_false": True,
                        "baseline_only": True,
                        "future_targets_labels_and_free_text_discarded": True,
                        "only_training_validation_read": True,
                    },
                )
            for split, data in caches.items():
                np.savez_compressed(output / f"frozen_{split}_cache.npz", **data)
            save(
                output / "data_audit.json",
                {
                    **audit,
                    "source_files": {
                        "training": {
                            "path": str(train_path),
                            "sha256": file_sha(train_path),
                        },
                        "validation": {
                            "path": str(val_path),
                            "sha256": file_sha(val_path),
                        },
                    },
                    "only_training_validation_read": True,
                },
            )
            save(
                output / "curve_training_oracle.json",
                analytic_training_floors(
                    train,
                    caches["training"]["base_slope"],
                    cfg["knots_years"],
                    cfg["max_correction_liters"],
                ),
            )
            save(
                output / "source_checkpoint_receipt.json",
                {
                    "source_checkpoint": str(source),
                    "source_files_sha256": source_hashes,
                    "script_sha256": file_sha(__file__),
                    "model_module_sha256": file_sha(
                        ROOT / "src/lungct/flexible_trajectory_v3.py"
                    ),
                    "input_intake_module_sha256": file_sha(
                        ROOT / "src/lungct/flexible_trajectory_v2.py"
                    ),
                    "encoding_layout": ENCODING_LAYOUT,
                    "curve_math_module_sha256": file_sha(
                        ROOT / "src/lungct/flexible_trajectory.py"
                    ),
                    "parent_model_module_sha256": file_sha(
                        ROOT / "src/lungct/clinical_fusion.py"
                    ),
                    "input_hook_sha256": file_sha(
                        ROOT / "src/lungct/expanded_inputs.py"
                    ),
                    "pretrained_parent_fully_frozen": True,
                    "encoding_cache_seconds": cache_seconds,
                },
            )
            save(
                output / "fitted_loss_scales.json",
                {
                    "fvc_scale_ml": cfg["fvc_scale_ml"],
                    "copd_loss_scale": cfg["copd_loss_scale"],
                    "training_only": True,
                },
            )
        ddp = DistributedDataParallel(
            model.curve_head, device_ids=[local], broadcast_buffers=False
        )
        trainable = list(model.curve_head.parameters())
        optimizer = torch.optim.AdamW(
            trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        steps_per_epoch = math.ceil(
            max(Counter(r["task"] for r in train).values())
            / (world * cfg["per_device_batch_size"])
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            max(1, int(steps_per_epoch * cfg["max_epochs"] * 0.03)),
            steps_per_epoch * cfg["max_epochs"],
        )
        trace = []
        step = 0
        best_train = best_val = float("inf")
        best_train_epoch = best_val_epoch = 0

        def measure(epoch, stochastic=None):
            metric = None
            if rank == 0:
                tr = evaluate_head(
                    model.curve_head,
                    tensors["training"],
                    targetsets["training"],
                    train,
                    cfg,
                    epoch,
                    output / "train_eval" / f"predictions_epoch_{epoch:03}.jsonl",
                )
                va = evaluate_head(
                    model.curve_head,
                    tensors["validation"],
                    targetsets["validation"],
                    validation,
                    cfg,
                    epoch,
                    output / "validation_eval" / f"predictions_epoch_{epoch:03}.jsonl",
                )
                metric = {
                    "epoch": epoch,
                    "update": step,
                    "training": tr,
                    "validation": va,
                    "train_validation_gap": va["joint_selection_score"]
                    - tr["joint_selection_score"],
                    "stochastic_training": stochastic,
                    "elapsed_seconds": time.monotonic() - started,
                }
            values = [metric]
            dist.broadcast_object_list(values, src=0)
            return values[0]

        def save_state(name):
            save_flexible_model(model, checkpoint / name, source)

        initial = measure(0)
        best_train = initial["training"]["joint_selection_score"]
        best_val = initial["validation"]["joint_selection_score"]
        if rank == 0:
            trace.append(initial)
            save_state("best_training")
            save_state("best_validation")
            save(output / "initial_metrics.json", initial)
            print(json.dumps({"event": "initial", **initial}), flush=True)
        dist.barrier()
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.curve_head.train()
            sums = torch.zeros(4, device=device, dtype=torch.float64)
            for indices in balanced_batches(
                train, cfg["per_device_batch_size"], rank, world, cfg["seed"], epoch
            ):
                idx = torch.tensor(indices, device=device)
                target = targetsets["training"]
                cache = tensors["training"]
                optimizer.zero_grad(set_to_none=True)
                coefficients = cfg["max_correction_liters"] * torch.tanh(
                    ddp(cache["features"][idx]).float()
                )
                prediction = target["baseline"][idx, None] + 1000 * (
                    cache["base_slope"][idx, None] * target["times"][idx]
                    + (coefficients[:, None, :] * target["basis"][idx]).sum(-1)
                )
                mse = (
                    ((prediction - target["observed"][idx]) / cfg["fvc_scale_ml"]) ** 2
                    * target["mask"][idx]
                ).sum(1) / target["mask"][idx].sum(1).clamp(min=1)
                f = target["fibrosis"][idx]
                fvc_loss = (mse * f).sum() / f.sum().clamp(min=1)
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    cache["copd_logit"][idx], target["labels"][idx], reduction="none"
                )
                copd_loss = (bce * (~f)).sum() / (~f).sum().clamp(min=1)
                penalty = (coefficients.square().mean(1) * f).sum() / f.sum().clamp(
                    min=1
                )
                loss = (
                    0.5 * (fvc_loss + copd_loss / cfg["copd_loss_scale"])
                    + cfg.get("coefficient_l2", 0) * penalty
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite curve training loss")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"])
                if not torch.isfinite(grad):
                    raise ValueError("Nonfinite curve gradients")
                optimizer.step()
                scheduler.step()
                step += 1
                sums += torch.tensor(
                    [float(loss.detach()), float(fvc_loss.detach()), float(grad), 1],
                    device=device,
                    dtype=torch.float64,
                )
            dist.all_reduce(sums)
            metrics = measure(
                epoch,
                {
                    "joint_loss": float(sums[0] / sums[3]),
                    "fvc_mse_scaled": float(sums[1] / sums[3]),
                    "mean_gradient_norm": float(sums[2] / sums[3]),
                },
            )
            if metrics["training"]["joint_selection_score"] < best_train:
                best_train = metrics["training"]["joint_selection_score"]
                best_train_epoch = epoch
                if rank == 0:
                    save_state("best_training")
            if metrics["validation"]["joint_selection_score"] < best_val:
                best_val = metrics["validation"]["joint_selection_score"]
                best_val_epoch = epoch
                if rank == 0:
                    save_state("best_validation")
            if rank == 0:
                trace.append(metrics)
                save(output / "training_trace.json", trace)
                print(json.dumps({"event": "epoch", **metrics}), flush=True)
            dist.barrier()
        parent_after = parameter_hash(parent)
        head_after = parameter_hash(model.curve_head)
        if parent_before != parent_after:
            raise AssertionError("A frozen inherited model weight changed")
        receipt = {
            "rank": rank,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "parent_before_sha256": parent_before,
            "parent_after_sha256": parent_after,
            "parent_exactly_unchanged": True,
            "head_before_sha256": head_before,
            "head_after_sha256": head_after,
            "new_curve_head_changed": head_before != head_after,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
        }
        gathered = [None] * world
        dist.all_gather_object(gathered, receipt)
        if rank == 0:
            if len({r["head_after_sha256"] for r in gathered}) != 1:
                raise AssertionError("Distributed curve heads differ")
            save_state("last")
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "step": step,
                },
                checkpoint / "training_state.pt",
            )
            save(
                output / "training_receipt.json",
                {
                    "status": "completed",
                    "world_size": world,
                    "trained_epochs": epoch,
                    "maximum_epochs": cfg["max_epochs"],
                    "early_stopped": False,
                    "optimizer_updates": step,
                    "expected_optimizer_updates": steps_per_epoch * cfg["max_epochs"],
                    "best_training_epoch": best_train_epoch,
                    "best_training_score": best_train,
                    "best_validation_epoch": best_val_epoch,
                    "best_validation_score": best_val,
                    "initial_metrics": initial,
                    "final_metrics": trace[-1],
                    "best_training_metrics": next(
                        r for r in trace if r["epoch"] == best_train_epoch
                    ),
                    "best_validation_metrics": next(
                        r for r in trace if r["epoch"] == best_val_epoch
                    ),
                    "trainable_parameters": sum(p.numel() for p in trainable),
                    "total_parameters_including_frozen_parent": sum(
                        p.numel() for p in model.parameters()
                    ),
                    "rank_receipts": gathered,
                    "parent_source_checkpoint": str(source),
                    "source_checkpoint_exactly_unchanged": checkpoint_files(source)
                    == source_hashes,
                    "parent_and_COPD_completely_frozen": True,
                    "all_train_validation_encoded_once": True,
                    "cache_seconds": cache_seconds,
                    "calibration_or_test_data_read": False,
                    "clinical_validation": False,
                    "elapsed_seconds": time.monotonic() - started,
                },
            )
            print(
                json.dumps(
                    {
                        "event": "complete",
                        "epochs": epoch,
                        "updates": step,
                        "best_training_epoch": best_train_epoch,
                        "best_validation_epoch": best_val_epoch,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
