#!/usr/bin/env python3
'Continue saved shared-Qwen weights on explicit train/validation inputs only.'

from __future__ import annotations

import argparse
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
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.shared_llm import (
    collate_inputs,
    load_shared_model,
    multitask_loss,
    prepare_record_inputs,
    save_shared_model,
)


def checkpoint_files(directory):
    directory = Path(directory).resolve()
    files = {
        str(p.relative_to(directory)): file_sha(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
    if not {"model_config.json", "task_modules.safetensors"}.issubset(files):
        raise ValueError("A complete saved source checkpoint is required")
    return files


def warm_start_model(source, freeze_adapter=False, device="cpu"):
    """Load fitted modules and enable only selected adapter/task parameters."""
    model = load_shared_model(source, device=device)
    for name, parameter in model.backbone.named_parameters():
        parameter.requires_grad_(not freeze_adapter and "lora_" in name)
    model.train()
    return model


def predict_cached(
    model, records, encoded, pad_token_id, device, batch_size, collate_fn
):
    """Use once-validated/tokenized baseline inputs throughout optimization."""
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = {
                k: v.to(device)
                for k, v in collate_fn(
                    encoded[start : start + batch_size], pad_token_id
                ).items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
            for i, record in enumerate(records[start : start + batch_size]):
                row = {
                    "patient_id": record["patient_id"],
                    "task": record["task"],
                    "ct_present_used": bool(batch["ct_present"][i]),
                }
                if record["task"] == "fibrosis":
                    row["fibrosis_slope_1000ml"] = float(
                        outputs["fibrosis_slope_1000ml"][i]
                    )
                else:
                    logit = outputs["copd_logit"][i]
                    row.update(
                        copd_logit=float(logit),
                        copd_probability=float(torch.sigmoid(logit)),
                    )
                for key in ["fibrosis_residual_1000ml", "copd_residual_logit"]:
                    if key in outputs:
                        row[key] = float(outputs[key][i])
                result.append(row)
    return result


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parameter_sha(model, which):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        selected = (
            (which == "base" and name.startswith("backbone.") and "lora_" not in name)
            or (which == "trainable" and parameter.requires_grad)
            or (which == "lora" and "lora_" in name)
            or (which == "frozen" and not parameter.requires_grad)
        )
        if selected:
            digest.update(name.encode())
            digest.update(
                parameter.detach()
                .contiguous()
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
            )
    return digest.hexdigest()


def validate_records(train, validation):
    groups = {"train": train, "validation": validation}
    ids = {}
    for split, records in groups.items():
        ids[split] = {r["patient_id"] for r in records}
        if len(ids[split]) != len(records):
            raise ValueError(f"Duplicate patients in {split}")
        if {r["task"] for r in records} != {"fibrosis", "copd"}:
            raise ValueError("Both tasks are required in train and validation")
        for row in records:
            if row.get("split", split) != split:
                raise ValueError(
                    "Record split disagrees with supplied training/validation file"
                )
            if row["task"] == "fibrosis":
                targets = row["targets"]
                if not targets or any(
                    t["elapsed_years"] <= 0
                    or not np.isfinite([t["elapsed_years"], t["fvc_ml"]]).all()
                    for t in targets
                ):
                    raise ValueError(
                        "Future fibrosis targets must be finite and strictly later than baseline"
                    )
                if any(
                    t.get("week", row["baseline_week"] + 52 * t["elapsed_years"])
                    <= row.get("landmark_week", row["baseline_week"])
                    for t in targets
                ):
                    raise ValueError(
                        "Future targets must follow the clinical assessment"
                    )
            elif row["label"] not in (0, 1):
                raise ValueError("COPD labels must be binary")
    if ids["train"] & ids["validation"]:
        raise ValueError("Training and validation patients overlap")
    return {
        split: {
            "patients": len(records),
            "task_counts": dict(Counter(r["task"] for r in records)),
            "patient_ids": sorted(ids[split]),
        }
        for split, records in groups.items()
    }


def balanced_batches(records, batch_size, rank, world, seed, epoch):
    rng = np.random.default_rng(seed + epoch)
    by_task = [
        np.asarray([i for i, r in enumerate(records) if r["task"] == task])
        for task in ("fibrosis", "copd")
    ]
    steps = math.ceil(max(map(len, by_task)) / (world * batch_size))
    size = steps * world * batch_size
    streams = []
    for indices in by_task:
        pieces = []
        while sum(map(len, pieces)) < size:
            pieces.append(rng.permutation(indices))
        streams.append(np.concatenate(pieces)[:size].reshape(steps, world, batch_size))
    for step in range(steps):
        yield np.concatenate([stream[step, rank] for stream in streams]).tolist()


def training_persistence_scale(records):
    """Train-only equal-patient baseline-persistence RMSE, floored at 25mL."""
    per_patient = [
        np.mean(
            [
                (target["fvc_ml"] - row["baseline_fvc_ml"]) ** 2
                for target in row["targets"]
            ]
        )
        for row in records
        if row["task"] == "fibrosis"
    ]
    if not per_patient or not np.isfinite(per_patient).all():
        raise ValueError(
            "Finite fibrosis training observations are required for loss scaling"
        )
    return max(25.0, float(np.sqrt(np.mean(per_patient))))


def collate_training(
    records, encoded, indices, pad_token_id, device, collate_fn=collate_inputs
):
    selected = [records[i] for i in indices]
    inputs = collate_fn([encoded[i] for i in indices], pad_token_id)
    count = max(1, max(len(r.get("targets", [])) for r in selected))
    batch = len(selected)
    targets = {
        "task_ids": torch.tensor([int(r["task"] == "copd") for r in selected]),
        "baseline_fvc_ml": torch.tensor(
            [r.get("baseline_fvc_ml", 0) for r in selected], dtype=torch.float32
        ),
        "elapsed_years": torch.zeros(batch, count),
        "target_fvc_ml": torch.zeros(batch, count),
        "target_mask": torch.zeros(batch, count),
        "copd_labels": torch.tensor(
            [r.get("label", 0) for r in selected], dtype=torch.float32
        ),
    }
    for i, row in enumerate(selected):
        if row["task"] == "fibrosis":
            for j, target in enumerate(row["targets"]):
                targets["elapsed_years"][i, j] = target["elapsed_years"]
                targets["target_fvc_ml"][i, j] = target["fvc_ml"]
                targets["target_mask"][i, j] = 1
    return (
        {k: v.to(device) for k, v in inputs.items()},
        {k: v.to(device) for k, v in targets.items()},
    )


def evaluate(
    model,
    records,
    encoded,
    pad_token_id,
    cfg,
    rank,
    world,
    device,
    epoch,
    output,
    collate_fn=collate_inputs,
):
    model.eval()
    local = predict_cached(
        model,
        records[rank::world],
        encoded[rank::world],
        pad_token_id,
        device,
        cfg["per_device_batch_size"] * 2,
        collate_fn,
    )
    gathered = [None] * world
    dist.all_gather_object(gathered, local)
    result = None
    if rank == 0:
        predictions = sorted(
            [r for group in gathered for r in group], key=lambda r: r["patient_id"]
        )
        source = {r["patient_id"]: r for r in records}
        mse, mae, copd_loss, labels, logits = [], [], [], [], []
        for pred in predictions:
            row = source[pred["patient_id"]]
            if row["task"] == "fibrosis":
                errors = np.asarray(
                    [
                        row["baseline_fvc_ml"]
                        + 1000 * pred["fibrosis_slope_1000ml"] * r["elapsed_years"]
                        - r["fvc_ml"]
                        for r in row["targets"]
                    ]
                )
                mse.append(float(np.mean((errors / 1000) ** 2)))
                mae.append(float(np.mean(np.abs(errors))))
                pred["patient_mse_normalized"] = mse[-1]
                pred["patient_mae_ml"] = mae[-1]
            else:
                label, logit = int(row["label"]), pred["copd_logit"]
                labels.append(label)
                logits.append(logit)
                copd_loss.append(float(np.logaddexp(0, logit) - label * logit))
                pred["label"] = label
        from sklearn.metrics import average_precision_score, roc_auc_score

        result = {
            "epoch": epoch,
            "joint_selection_score": 0.5
            * (
                np.mean(mse) * (1000 / cfg["fvc_scale_ml"]) ** 2
                + np.mean(copd_loss) / cfg["copd_loss_scale"]
            ),
            "fibrosis_patient_mse_normalized": float(np.mean(mse)),
            "fibrosis_mse_loss_scaled": float(
                np.mean(mse) * (1000 / cfg["fvc_scale_ml"]) ** 2
            ),
            "copd_bce_loss_scaled": float(np.mean(copd_loss) / cfg["copd_loss_scale"]),
            "fibrosis_patient_rmse_ml": float(1000 * np.sqrt(np.mean(mse))),
            "fibrosis_patient_mae_ml": float(np.mean(mae)),
            "fibrosis_patients": len(mse),
            "copd_bce": float(np.mean(copd_loss)),
            "copd_patients": len(labels),
            "copd_auroc": float(roc_auc_score(labels, logits))
            if len(set(labels)) == 2
            else None,
            "copd_average_precision": float(average_precision_score(labels, logits))
            if len(set(labels)) == 2
            else None,
            "copd_accuracy_05": float(
                np.mean((np.asarray(logits) >= 0) == np.asarray(labels))
            ),
        }
        with (output / f"validation_predictions_epoch_{epoch:02}.jsonl").open(
            "w"
        ) as stream:
            for row in predictions:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    values = [result]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/shared_lung_continued_lora.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cfg = {
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
        "fvc_scale_ml": 1000.0,
        "copd_loss_scale": 1.0,
        "model_type": "weight_continuation",
        "freeze_adapter": False,
        **cfg,
    }
    rank, world, local = (
        int(os.environ.get(k, d))
        for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0))
    )
    torch.set_num_threads(8)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    seed = cfg["seed"]
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output, checkpoint = (ROOT / cfg[k] for k in ("output_dir", "checkpoint_dir"))
    source = (ROOT / cfg["source_checkpoint"]).resolve()
    if source in (
        checkpoint.resolve(),
        (checkpoint / "best").resolve(),
        (checkpoint / "last").resolve(),
    ):
        raise ValueError("Continuation must use a separate new output checkpoint")
    source_hashes = checkpoint_files(source)
    try:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            checkpoint.mkdir(parents=True, exist_ok=True)
            if (output / "locked_config.json").exists():
                raise FileExistsError(
                    "Preserve the previous run; choose fresh output/checkpoint directories"
                )
            save(output / "locked_config.json", cfg)
            save(
                output / "source_checkpoint_receipt.json",
                {
                    "source_checkpoint": str(source),
                    "source_files_sha256": source_hashes,
                    "initialization": "all fitted source adapter and task weights loaded",
                    "optimizer_state": "reset: source best weights have no matching optimizer/scheduler state",
                    "source_final_training_state_not_used": True,
                    "training_semantics": "weight warm start with new AdamW and cosine schedule; not an exact optimizer-state resume",
                    "script_sha256": file_sha(__file__),
                    "old_trainer_sha256": file_sha(
                        ROOT / "scripts/train_shared_llm.py"
                    ),
                    "old_model_source_sha256": file_sha(
                        ROOT / "src/lungct/shared_llm.py"
                    ),
                },
            )
        dist.barrier()
        train_path, validation_path = (
            ROOT / cfg[k] for k in ("train_jsonl", "validation_jsonl")
        )
        train = [
            json.loads(line)
            for line in train_path.read_text().splitlines()
            if line.strip()
        ]
        validation = [
            json.loads(line)
            for line in validation_path.read_text().splitlines()
            if line.strip()
        ]
        audit = validate_records(train, validation)
        if cfg["fvc_scale_ml"] == "training_persistence_rmse":
            cfg["fvc_scale_ml"] = training_persistence_scale(train)
        cfg["fvc_scale_ml"] = float(cfg["fvc_scale_ml"])
        if cfg["fvc_scale_ml"] <= 0 or cfg["copd_loss_scale"] <= 0:
            raise ValueError("Training loss scales must be positive")
        if rank == 0:
            save(
                output / "fitted_loss_scales.json",
                {
                    "fvc_scale_ml": cfg["fvc_scale_ml"],
                    "copd_loss_scale": cfg["copd_loss_scale"],
                    "training_only": True,
                    "fibrosis_training_patients": sum(
                        r["task"] == "fibrosis" for r in train
                    ),
                },
            )
        audit.update(
            source_files={
                "train": {"path": str(train_path), "sha256": file_sha(train_path)},
                "validation": {
                    "path": str(validation_path),
                    "sha256": file_sha(validation_path),
                },
            },
            test_or_calibration_files_opened=False,
            patient_disjoint=True,
        )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / cfg["model_dir"], local_files_only=True, trust_remote_code=False
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        prepare_fn, collate_fn, save_fn = (
            prepare_record_inputs,
            collate_inputs,
            save_shared_model,
        )
        if cfg["model_type"] == "clinical_fusion":
            from lungct.clinical_fusion import (
                build_fusion_from_checkpoint,
                collate_fusion_inputs,
                prepare_fusion_record,
                save_fusion_model,
            )

            model = build_fusion_from_checkpoint(
                source, train, device=device, **cfg.get("fusion", {})
            )
            for name, parameter in model.backbone.named_parameters():
                parameter.requires_grad_(not cfg["freeze_adapter"] and "lora_" in name)
            prepare_fn = lambda record, tokenizer, max_tokens, root, prior: (
                prepare_fusion_record(record, tokenizer, max_tokens, root, model)
            )
            collate_fn, save_fn = collate_fusion_inputs, save_fusion_model
        elif cfg["model_type"] != "weight_continuation":
            raise ValueError("Unknown continued model type")
        else:
            model = warm_start_model(source, cfg["freeze_adapter"], device)
        clinical_prior_config = model.clinical_prior_config
        if rank == 0 and clinical_prior_config is not None:
            save(output / "fixed_clinical_priors.json", clinical_prior_config)
        encoded = [
            prepare_fn(r, tokenizer, cfg["max_tokens"], ROOT, clinical_prior_config)
            for r in train
        ]
        encoded_validation = [
            prepare_fn(r, tokenizer, cfg["max_tokens"], ROOT, clinical_prior_config)
            for r in validation
        ]
        audit["training_ct_feature_cases"] = sum(e["ct_present"] for e in encoded)
        if rank == 0:
            save(output / "data_audit.json", audit)
        model.modality_dropout = cfg.get("modality_dropout", model.modality_dropout)
        model.architecture_config["modality_dropout"] = model.modality_dropout
        if cfg.get("gradient_checkpointing", False):
            model.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        ddp = DistributedDataParallel(
            model,
            device_ids=[local],
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        bare = ddp.module
        
        before = {
            key: parameter_sha(bare, key)
            for key in ("base", "lora", "trainable", "frozen")
        }
        trainable = [p for p in bare.parameters() if p.requires_grad]
        names = [name for name, p in bare.named_parameters() if p.requires_grad]
        if any(name.startswith("backbone.") and "lora_" not in name for name in names):
            raise ValueError("A pretrained base parameter is unexpectedly trainable")
        parameter_groups = []
        for backbone_group in (True, False):
            parameters = [
                p
                for name, p in bare.named_parameters()
                if p.requires_grad and name.startswith("backbone.") == backbone_group
            ]
            if parameters:
                parameter_groups.append(
                    {
                        "params": parameters,
                        "lr": cfg["learning_rate"]
                        if backbone_group
                        else cfg.get("task_learning_rate", cfg["learning_rate"]),
                    }
                )
        optimizer = torch.optim.AdamW(
            parameter_groups, weight_decay=cfg["weight_decay"]
        )
        steps_per_epoch = math.ceil(
            max(Counter(r["task"] for r in train).values())
            / (world * cfg["per_device_batch_size"])
        )
        total_steps = steps_per_epoch * cfg["max_epochs"]
        from transformers import get_cosine_schedule_with_warmup

        scheduler = get_cosine_schedule_with_warmup(
            optimizer, max(1, int(total_steps * 0.05)), total_steps
        )
        trace = []
        started = time.monotonic()
        initial = evaluate(
            bare,
            validation,
            encoded_validation,
            tokenizer.pad_token_id,
            cfg,
            rank,
            world,
            device,
            0,
            output,
            collate_fn,
        )
        best, best_epoch = initial["joint_selection_score"], 0
        if rank == 0:
            trace.append(initial)
            save_fn(
                bare,
                checkpoint / "best",
                ROOT / cfg["model_dir"],
                {
                    "r": cfg["lora_r"],
                    "alpha": cfg["lora_alpha"],
                    "dropout": cfg["lora_dropout"],
                },
            )
            save(output / "initial_validation.json", initial)
            print(json.dumps({"event": "initial_validation", **initial}), flush=True)
        dist.barrier()
        step = 0
        for epoch in range(1, cfg["max_epochs"] + 1):
            bare.train()
            torch.manual_seed(seed + 1000 * epoch + rank)
            sums = torch.zeros(6, device=device, dtype=torch.float64)
            for indices in balanced_batches(
                train, cfg["per_device_batch_size"], rank, world, seed, epoch
            ):
                inputs, targets = collate_training(
                    train, encoded, indices, tokenizer.pad_token_id, device, collate_fn
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = ddp(**inputs)
                    losses = multitask_loss(
                        prediction,
                        **targets,
                        fvc_scale_ml=cfg["fvc_scale_ml"],
                        copd_loss_scale=cfg["copd_loss_scale"],
                    )
                fibrosis = targets["task_ids"] == 0
                copd = ~fibrosis
                residual_penalty = 0.5 * (
                    (
                        prediction["fibrosis_residual_1000ml"].square()
                        * (1000 / cfg["fvc_scale_ml"]) ** 2
                        * fibrosis
                    ).sum()
                    / fibrosis.sum().clamp(min=1)
                    + (prediction["copd_residual_logit"].square() * copd).sum()
                    / copd.sum().clamp(min=1)
                )
                loss = (
                    losses["loss"]
                    + cfg.get("residual_regularization", 0) * residual_penalty
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite shared-model training loss")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"])
                if not torch.isfinite(grad):
                    raise ValueError("Nonfinite shared-model gradient")
                optimizer.step()
                scheduler.step()
                step += 1
                sums += torch.tensor(
                    [
                        float(loss.detach()),
                        float(losses["fibrosis_mse"].detach()),
                        float(losses["copd_bce"].detach()),
                        float(grad),
                        float(residual_penalty.detach()),
                        1,
                    ],
                    device=device,
                    dtype=torch.float64,
                )
            dist.all_reduce(sums)
            metrics = evaluate(
                bare,
                validation,
                encoded_validation,
                tokenizer.pad_token_id,
                cfg,
                rank,
                world,
                device,
                epoch,
                output,
                collate_fn,
            )
            metrics.update(
                train_joint_loss=float(sums[0] / sums[5]),
                train_fibrosis_mse=float(sums[1] / sums[5]),
                train_copd_bce=float(sums[2] / sums[5]),
                mean_gradient_norm=float(sums[3] / sums[5]),
                train_residual_penalty=float(sums[4] / sums[5]),
                update=step,
                elapsed_seconds=time.monotonic() - started,
            )
            if metrics["joint_selection_score"] < best:
                best, best_epoch = metrics["joint_selection_score"], epoch
                if rank == 0:
                    save_fn(
                        bare,
                        checkpoint / "best",
                        ROOT / cfg["model_dir"],
                        {
                            "r": cfg["lora_r"],
                            "alpha": cfg["lora_alpha"],
                            "dropout": cfg["lora_dropout"],
                        },
                    )
            if rank == 0:
                trace.append(metrics)
                save(output / "training_trace.json", trace)
                save(
                    checkpoint / "selection.json",
                    {
                        "selected_epoch": best_epoch,
                        "best_joint_validation_score": best,
                        "criterion": "Minimum equally weighted FVC_MSE/fitted_scale^2 and COPD_BCE/configured_scale; epochs0..max; no calibration/test targets used",
                        "fvc_scale_ml": cfg["fvc_scale_ml"],
                        "copd_loss_scale": cfg["copd_loss_scale"],
                    },
                )
                print(json.dumps({"event": "epoch", **metrics}), flush=True)
            dist.barrier()
            if (
                cfg.get("early_stopping_patience")
                and epoch - best_epoch >= cfg["early_stopping_patience"]
            ):
                break
        bare.eval()
        after = {
            key: parameter_sha(bare, key)
            for key in ("base", "lora", "trainable", "frozen")
        }
        if before["base"] != after["base"]:
            raise AssertionError("Frozen pretrained base parameters changed")
        if before["frozen"] != after["frozen"]:
            raise AssertionError("A frozen parameter changed during continuation")
        rank_receipt = {
            "rank": rank,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "before_sha256": before,
            "after_sha256": after,
            "base_parameters_exactly_unchanged": True,
            "all_frozen_parameters_exactly_unchanged": True,
            "lora_parameters_changed": before["lora"] != after["lora"],
            "trainable_parameters_changed": before["trainable"] != after["trainable"],
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
        }
        gathered = [None] * world
        dist.all_gather_object(gathered, rank_receipt)
        if rank == 0:
            if len({r["after_sha256"]["trainable"] for r in gathered}) != 1:
                raise AssertionError("DDP trainable parameters differ across ranks")
            save_fn(
                bare,
                checkpoint / "last",
                ROOT / cfg["model_dir"],
                {
                    "r": cfg["lora_r"],
                    "alpha": cfg["lora_alpha"],
                    "dropout": cfg["lora_dropout"],
                },
            )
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
                    "early_stopped": epoch < cfg["max_epochs"],
                    "loss_scaling": {
                        "fvc_scale_ml": cfg["fvc_scale_ml"],
                        "copd_loss_scale": cfg["copd_loss_scale"],
                        "training_only": True,
                    },
                    "optimizer_updates": step,
                    "selected_epoch": best_epoch,
                    "selected_validation_score": best,
                    "initial_validation": initial,
                    "selected_validation": next(
                        r for r in trace if r["epoch"] == best_epoch
                    ),
                    "trainable_parameters": sum(p.numel() for p in trainable),
                    "total_parameters": sum(p.numel() for p in bare.parameters()),
                    "trainable_parameter_names": names,
                    "rank_receipts": gathered,
                    "task_balancing": "Per step per rank, equal fibrosis and COPD patients; shorter task oversampled with shuffled cycles",
                    "patient_weighting": "FVC squared errors averaged within patient, then across patients",
                    "calibration_or_test_data_read": False,
                    "clinical_validation": False,
                    "clinical_prior_mode": cfg.get("clinical_prior_mode", "none"),
                    "model_type": cfg["model_type"],
                    "source_checkpoint": str(source),
                    "source_checkpoint_files_sha256": source_hashes,
                    "source_checkpoint_exactly_unchanged": checkpoint_files(source)
                    == source_hashes,
                    "weight_warm_start": True,
                    "optimizer_state_restarted": True,
                    "validation_inputs_cached": True,
                    "training_state_scope": "Optimizer/scheduler saved for NEW final/last checkpoint, not best checkpoint",
                    "elapsed_seconds": time.monotonic() - started,
                },
            )
            print(
                json.dumps(
                    {
                        "event": "complete",
                        "best_epoch": best_epoch,
                        "best_validation_score": best,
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
