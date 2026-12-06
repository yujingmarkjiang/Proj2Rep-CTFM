#!/usr/bin/env python3
'High-fit continuation on expanded real-label training cohorts.'

from __future__ import annotations

import argparse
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
from train_shared_lung_continued import (
    ROOT,
    balanced_batches,
    checkpoint_files,
    collate_training,
    evaluate,
    file_sha,
    parameter_sha,
    save,
    training_persistence_scale,
    validate_records,
)

sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import (
    collate_fusion_inputs,
    configure_fusion_training,
    load_fusion_model,
    save_fusion_model,
)
from lungct.expanded_inputs import prepare_expanded_record
from lungct.shared_llm import multitask_loss


def capacity_model(source, device="cpu", disable_dropout=True):
    """Train adapters and every small task module, never foundation weights."""
    model = load_fusion_model(source, device=device)
    configure_fusion_training(model, freeze_adapter=False, freeze_original_tasks=False)
    
    
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("backbone.") or "lora_" in name)
    if disable_dropout:
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        model.architecture_config["head_dropout"] = 0.0
        for adapter in model.backbone.peft_config.values():
            adapter.lora_dropout = 0.0
    return model


def training_selection_score(metrics):
    """Choose observed training fit explicitly, without consulting validation."""
    score = float(metrics["joint_selection_score"])
    if not math.isfinite(score):
        raise ValueError("A finite deterministic training objective is required")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/lung_expanded_fit.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get("early_stopping_patience"):
        raise ValueError("The capacity experiment must not enable early stopping")
    rank, world, local = (
        int(os.environ.get(k, d))
        for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0))
    )
    torch.set_num_threads(8)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    seed = int(cfg["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output, checkpoint = (ROOT / cfg[k] for k in ("output_dir", "checkpoint_dir"))
    source = (ROOT / cfg["source_checkpoint"]).resolve()
    if checkpoint.resolve() in (source, source.parent):
        raise ValueError("Capacity outputs must preserve the source checkpoint")
    source_hashes = checkpoint_files(source)
    try:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            checkpoint.mkdir(parents=True, exist_ok=True)
            if (output / "locked_config.json").exists():
                raise FileExistsError("Choose a fresh capacity output directory")
            for split in ["train_eval", "validation_eval"]:
                (output / split).mkdir()
            save(output / "locked_config.json", cfg)
            save(
                output / "source_checkpoint_receipt.json",
                {
                    "source_checkpoint": str(source),
                    "source_files_sha256": source_hashes,
                    "initialization": "all saved fusion, adapter and task weights copied; numeric preprocessing not refitted",
                    "optimizer": "fresh AdamW/cosine; not an exact optimizer-state resume",
                    "script_sha256": file_sha(__file__),
                    "source_module_sha256": file_sha(
                        ROOT / "src/lungct/clinical_fusion.py"
                    ),
                    "expanded_input_hook_sha256": file_sha(
                        ROOT / "src/lungct/expanded_inputs.py"
                    ),
                    "previous_trainer_sha256": file_sha(
                        ROOT / "scripts/train_shared_lung_continued.py"
                    ),
                    "experimental_intent": "substantial overfitting accepted; training fit is not clinical validation",
                },
            )
        dist.barrier()
        train_path, validation_path = (
            ROOT / cfg[k] for k in ("train_jsonl", "validation_jsonl")
        )
        train = [
            json.loads(s) for s in train_path.read_text().splitlines() if s.strip()
        ]
        validation = [
            json.loads(s) for s in validation_path.read_text().splitlines() if s.strip()
        ]
        audit = validate_records(train, validation)
        cfg["fvc_scale_ml"] = training_persistence_scale(train)
        model = capacity_model(source, device, cfg.get("disable_dropout", True))
        if not set(model.numeric_state["train_patient_ids"]).issubset(
            {r["patient_id"] for r in train}
        ):
            raise ValueError(
                "Expanded cohort must retain all original numeric-preprocessing training patients"
            )
        model.modality_dropout = float(cfg.get("modality_dropout", 0))
        model.architecture_config["modality_dropout"] = model.modality_dropout
        from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / cfg["model_dir"], local_files_only=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        encoded = [
            prepare_expanded_record(r, tokenizer, cfg["max_tokens"], ROOT, model)
            for r in train
        ]
        encoded_validation = [
            prepare_expanded_record(r, tokenizer, cfg["max_tokens"], ROOT, model)
            for r in validation
        ]
        if rank == 0:
            audit.update(
                source_files={
                    "train": {"path": str(train_path), "sha256": file_sha(train_path)},
                    "validation": {
                        "path": str(validation_path),
                        "sha256": file_sha(validation_path),
                    },
                },
                saved_numeric_preprocessing_reused=True,
                expanded_real_label_cohort=True,
                test_or_calibration_files_opened=False,
            )
            save(output / "data_audit.json", audit)
            save(
                output / "fitted_loss_scales.json",
                {
                    "fvc_scale_ml": cfg["fvc_scale_ml"],
                    "copd_loss_scale": cfg["copd_loss_scale"],
                    "training_only": True,
                },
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
            raise AssertionError("Only pretrained-transformer adapters may train")
        groups = []
        for backbone_group in [True, False]:
            parameters = [
                p
                for name, p in bare.named_parameters()
                if p.requires_grad and name.startswith("backbone.") == backbone_group
            ]
            if parameters:
                groups.append(
                    {
                        "params": parameters,
                        "lr": cfg["learning_rate"]
                        if backbone_group
                        else cfg["task_learning_rate"],
                    }
                )
        optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        steps_per_epoch = math.ceil(
            max(Counter(r["task"] for r in train).values())
            / (world * cfg["per_device_batch_size"])
        )
        total_steps = steps_per_epoch * cfg["max_epochs"]
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, max(1, int(total_steps * 0.03)), total_steps
        )
        started = time.monotonic()
        trace = []
        best_train, best_val = float("inf"), float("inf")
        best_train_epoch, best_val_epoch = 0, 0
        step = 0

        def save_state(name):
            save_fusion_model(
                bare,
                checkpoint / name,
                ROOT / cfg["model_dir"],
                {
                    "r": 8,
                    "alpha": 16,
                    "dropout": 0.0 if cfg.get("disable_dropout") else 0.05,
                },
            )

        def measure(epoch, stochastic=None):
            train_metrics = evaluate(
                bare,
                train,
                encoded,
                tokenizer.pad_token_id,
                cfg,
                rank,
                world,
                device,
                epoch,
                output / "train_eval",
                collate_fusion_inputs,
            )
            val_metrics = evaluate(
                bare,
                validation,
                encoded_validation,
                tokenizer.pad_token_id,
                cfg,
                rank,
                world,
                device,
                epoch,
                output / "validation_eval",
                collate_fusion_inputs,
            )
            return {
                "epoch": epoch,
                "update": step,
                "training": train_metrics,
                "validation": val_metrics,
                "train_validation_gap": val_metrics["joint_selection_score"]
                - train_metrics["joint_selection_score"],
                "stochastic_training": stochastic,
                "elapsed_seconds": time.monotonic() - started,
            }

        initial = measure(0)
        best_train = training_selection_score(initial["training"])
        best_val = float(initial["validation"]["joint_selection_score"])
        if rank == 0:
            save_state("best_training")
            save_state("best_validation")
            trace.append(initial)
            save(output / "initial_metrics.json", initial)
            print(json.dumps({"event": "initial", **initial}), flush=True)
        dist.barrier()
        for epoch in range(1, cfg["max_epochs"] + 1):
            bare.train()
            torch.manual_seed(seed + 1000 * epoch + rank)
            sums = torch.zeros(5, device=device, dtype=torch.float64)
            for indices in balanced_batches(
                train, cfg["per_device_batch_size"], rank, world, seed, epoch
            ):
                inputs, targets = collate_training(
                    train,
                    encoded,
                    indices,
                    tokenizer.pad_token_id,
                    device,
                    collate_fusion_inputs,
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
                loss = losses["loss"]
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite capacity-fitting loss")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"])
                if not torch.isfinite(grad):
                    raise ValueError("Nonfinite capacity-fitting gradients")
                optimizer.step()
                scheduler.step()
                step += 1
                sums += torch.tensor(
                    [
                        float(loss.detach()),
                        float(losses["fibrosis_mse"].detach()),
                        float(losses["copd_bce"].detach()),
                        float(grad),
                        1,
                    ],
                    device=device,
                    dtype=torch.float64,
                )
            dist.all_reduce(sums)
            stochastic = {
                "joint_loss": float(sums[0] / sums[4]),
                "fibrosis_mse_scaled": float(sums[1] / sums[4]),
                "copd_bce": float(sums[2] / sums[4]),
                "mean_gradient_norm": float(sums[3] / sums[4]),
            }
            metrics = measure(epoch, stochastic)
            tscore = training_selection_score(metrics["training"])
            vscore = float(metrics["validation"]["joint_selection_score"])
            if tscore < best_train:
                best_train, best_train_epoch = tscore, epoch
                if rank == 0:
                    save_state("best_training")
            if vscore < best_val:
                best_val, best_val_epoch = vscore, epoch
                if rank == 0:
                    save_state("best_validation")
            if rank == 0:
                trace.append(metrics)
                save(output / "training_trace.json", trace)
                save(
                    checkpoint / "selection.json",
                    {
                        "best_training_epoch": best_train_epoch,
                        "best_training_score": best_train,
                        "best_validation_epoch": best_val_epoch,
                        "best_validation_score": best_val,
                        "early_stopping": False,
                        "intended_export": "best_training for explicit fit-capacity experiment; best_validation retained separately",
                    },
                )
                print(json.dumps({"event": "epoch", **metrics}), flush=True)
            dist.barrier()
        bare.eval()
        after = {
            key: parameter_sha(bare, key)
            for key in ("base", "lora", "trainable", "frozen")
        }
        if before["base"] != after["base"] or before["frozen"] != after["frozen"]:
            raise AssertionError(
                "A frozen parameter changed during the capacity experiment"
            )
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
            if len({x["after_sha256"]["trainable"] for x in gathered}) != 1:
                raise AssertionError(
                    "DDP task/adaptation parameters differ across ranks"
                )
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
                    "expected_optimizer_updates": total_steps,
                    "best_training_epoch": best_train_epoch,
                    "best_training_score": best_train,
                    "best_validation_epoch": best_val_epoch,
                    "best_validation_score": best_val,
                    "initial_metrics": initial,
                    "final_metrics": trace[-1],
                    "best_training_metrics": next(
                        x for x in trace if x["epoch"] == best_train_epoch
                    ),
                    "best_validation_metrics": next(
                        x for x in trace if x["epoch"] == best_val_epoch
                    ),
                    "trainable_parameters": sum(p.numel() for p in trainable),
                    "trainable_parameter_names": names,
                    "rank_receipts": gathered,
                    "foundation_weights_frozen": True,
                    "source_checkpoint": str(source),
                    "source_checkpoint_files_sha256": source_hashes,
                    "source_checkpoint_exactly_unchanged": checkpoint_files(source)
                    == source_hashes,
                    "optimizer_state_restarted": True,
                    "numeric_preprocessing_reused": True,
                    "calibration_or_test_data_read": False,
                    "clinical_validation": False,
                    "deliberate_overfit_accepted": True,
                    "expanded_real_label_cohort": True,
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
                        "best_training_score": best_train,
                        "best_validation_epoch": best_val_epoch,
                        "best_validation_score": best_val,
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
