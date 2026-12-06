#!/usr/bin/env python3
"""Independent frozen-BN CT development run. Never reads test input arrays."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from ct_pilot import ROOT, load_model, metrics, sha256, write_json
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(ROOT / "src"))
from lungct.adaptation import StableCTEncoder, stability_loss


def load_development_inputs(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text())
    records = manifest["records"]
    ownership = {}
    caches = set()
    for record in records:
        patient, split = record["patient_id"], record["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown partition")
        if manifest["patient_split"].get(patient) != split:
            raise ValueError("Record disagrees with patient partition")
        if record["cache"] in caches:
            raise ValueError("Duplicate cache record")
        caches.add(record["cache"])
        for series in (record["series_a"], record["series_b"]):
            if series in ownership and ownership[series] != (patient, split):
                raise ValueError("Series belongs to multiple patients or partitions")
            ownership[series] = (patient, split)
    selected = [r for r in records if r["split"] in ("train", "validation")]
    arrays = []
    for record in selected:
        path = (ROOT / record["cache"]).resolve()
        if not path.is_relative_to((ROOT / "data/processed/ct_pilot").resolve()):
            raise ValueError("Cache outside audited pilot directory")
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Cache hash mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as archive:
            pair = np.stack([archive["a"], archive["b"]]).astype(np.float32)
        if pair.shape != (2, 64, 64, 64):
            raise ValueError("Expected two 64-cube input views")
        if not np.isfinite(pair).all() or pair.min() < 0 or pair.max() > 1:
            raise ValueError("Invalid normalized cache values")
        arrays.append(pair)
    counts = {
        s: len({r["patient_id"] for r in selected if r["split"] == s})
        for s in ("train", "validation")
    }
    if min(counts.values()) < 2:
        raise ValueError(
            "Need at least two independent patients per development partition"
        )
    return selected, np.stack(arrays), counts


def encode(model, arrays, device):
    output = []
    model.eval()
    flattened = arrays.reshape(-1, 1, 64, 64, 64)
    with torch.inference_mode():
        for start in range(0, len(flattened), 4):
            x = torch.from_numpy(flattened[start : start + 4]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x)
            output.append(z.cpu().numpy())
    result = np.concatenate(output).reshape(len(arrays), 2, -1)
    if result.shape[-1] != 512 or not np.isfinite(result).all():
        raise ValueError("Invalid encoder features")
    return result


def all_true(condition, device):
    value = torch.as_tensor(int(condition), device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MIN)
    return bool(value.item())


def verify_synchronization(parameters, device):
    equal = True
    for parameter in parameters:
        reference = parameter.detach().clone()
        dist.broadcast(reference, src=0)
        equal = equal and torch.equal(reference, parameter.detach())
    if not all_true(equal, device):
        raise RuntimeError("Encoder parameters diverged across ranks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--validate-every", type=int, default=20)
    parser.add_argument("--local-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()
    if min(args.updates, args.validate_every, args.local_batch) < 1 or args.lr <= 0:
        parser.error(
            "Positive updates, batch, validation interval and learning rate required"
        )
    torch.set_num_threads(2)
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        run_dir = args.run_dir.resolve()
        
        if run_dir.exists():
            raise FileExistsError(f"Use a new run directory: {run_dir}")
        manifest_path = ROOT / "results/ct_pilot/manifest.json"
        records, arrays, counts = load_development_inputs(manifest_path)
        train_idx = [i for i, r in enumerate(records) if r["split"] == "train"]
        val_idx = [i for i, r in enumerate(records) if r["split"] == "validation"]
        by_patient = {}
        for i in train_idx:
            by_patient.setdefault(records[i]["patient_id"], []).append(i)
        patients = sorted(by_patient)
        if len(patients) < world * args.local_batch:
            raise ValueError("Global pair batch exceeds independent training patients")
        torch.manual_seed(args.seed)
        model = StableCTEncoder(load_model(device))
        buffers_before = {
            n: b.detach().clone() for n, b in model.encoder.named_buffers()
        }
        
        teacher = encode(model, arrays, device)
        reference_std = torch.from_numpy(teacher[train_idx].reshape(-1, 512).std(0)).to(
            device
        )
        baseline = metrics(teacher[val_idx], [records[i] for i in val_idx])
        ddp = DistributedDataParallel(
            model, device_ids=[local], broadcast_buffers=False
        )
        named = [(n, p) for n, p in model.encoder.named_parameters() if p.requires_grad]
        trained = [p for _, p in named]
        initial = [p.detach().clone() for p in trained]
        optimizer = torch.optim.AdamW(trained, lr=args.lr, weight_decay=0.01)
        config = {
            "clinical_use": "research_only",
            "bn_mode": "frozen_running_statistics",
            "bn_affine": "final_stage_trainable",
            "world_size": world,
            "global_pair_batch": world * args.local_batch,
            "development_patients": counts,
            "updates": args.updates,
            "learning_rate": args.lr,
            "seed": args.seed,
            "trainable_parameters": sum(p.numel() for p in trained),
            "trainable_names": [n for n, _ in named],
            "manifest_sha256": sha256(manifest_path),
            "base_sha256": sha256(ROOT / "models/pretrained/ct_fm/model.safetensors"),
            "script_sha256": sha256(Path(__file__)),
            "component_sha256": sha256(ROOT / "src/lungct/adaptation.py"),
            "torch": str(torch.__version__),
            "test_input_arrays_loaded": False,
            "test_metrics_computed": False,
            "teacher_features_recomputed": True,
            "scope": "development-only reconstruction invariance; public pretraining overlap possible",
            "objective": "pair_cosine + teacher_normalized_L2 + 0.1*relative_variance_penalty",
            "selection": "minimum validation drift among steps retaining >=80% baseline patient angular distance and feature variance",
        }
        if rank == 0:
            run_dir.mkdir(parents=True)
            write_json(run_dir / "config.json", config)
            write_json(run_dir / "baseline_validation.json", baseline)
            np.save(run_dir / "teacher_development_embeddings.npy", teacher)
        dist.barrier()
        start, best, best_step = time.monotonic(), float("inf"), None
        log, synchronization_checks = [], []
        for step in range(1, args.updates + 1):
            ddp.train()
            if any(m.training for m in model.encoder.modules()):
                raise RuntimeError("Foundation normalization no longer frozen")
            rng = np.random.default_rng(args.seed + step)
            chosen = rng.choice(patients, world * args.local_batch, replace=False)
            picks = [int(rng.choice(by_patient[p])) for p in chosen]
            indices = picks[rank * args.local_batch : (rank + 1) * args.local_batch]
            x = torch.from_numpy(arrays[indices].reshape(-1, 1, 64, 64, 64)).to(device)
            target = torch.from_numpy(teacher[indices].reshape(-1, 512)).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = ddp(x)
            global_features = torch.cat(all_gather(features), dim=0)
            loss, components = stability_loss(
                features, target, reference_std, global_features
            )
            if not all_true(torch.isfinite(loss).item(), device):
                raise ValueError("Nonfinite loss")
            loss.backward()
            gradients_finite = all(p.grad is not None for p in trained)
            if gradients_finite:
                gradients_finite = (
                    torch.stack([torch.isfinite(p.grad).all() for p in trained])
                    .all()
                    .item()
                )
            if not all_true(gradients_finite, device):
                raise ValueError("Missing or nonfinite final-stage gradients")
            torch.nn.utils.clip_grad_norm_(trained, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scalars = torch.stack([loss.detach(), *(v.detach() for v in components)])
            dist.all_reduce(scalars)
            scalars /= world
            item = {
                "step": step,
                "loss": scalars[0].item(),
                "pair": scalars[1].item(),
                "anchor": scalars[2].item(),
                "variance_penalty": scalars[3].item(),
                "finite_gradients_all_ranks": True,
            }
            if step == 1 or step % args.validate_every == 0 or step == args.updates:
                verify_synchronization(trained, device)
                synchronization_checks.append(step)
            if step % args.validate_every == 0 or step == args.updates:
                dist.barrier()
                payload = [None]
                if rank == 0:
                    try:
                        features = encode(model, arrays[val_idx], device)
                        report = metrics(
                            features, [records[i] for i in val_idx], teacher[val_idx]
                        )
                        variance_ratio = report[
                            "between_patient_feature_variance"
                        ] / max(baseline["between_patient_feature_variance"], 1e-12)
                        distance_ratio = report[
                            "between_patient_cosine_distance_mean"
                        ] / max(baseline["between_patient_cosine_distance_mean"], 1e-12)
                        eligible = variance_ratio >= 0.8 and distance_ratio >= 0.8
                        item.update(
                            validation=report,
                            eligible=eligible,
                            variance_retention=variance_ratio,
                            angular_distance_retention=distance_ratio,
                        )
                        if eligible and report["pair_cosine_distance_mean"] < best:
                            best, best_step = report["pair_cosine_distance_mean"], step
                            torch.save(
                                {
                                    "state_dict": {
                                        k: v.detach().cpu()
                                        for k, v in model.encoder.state_dict().items()
                                    },
                                    "config": config,
                                    "step": step,
                                    "validation": report,
                                },
                                run_dir / "best.pt",
                            )
                        payload[0] = {"ok": True}
                    except Exception as exc:  # noqa: BLE001 -- broadcast failures before all ranks raise
                        payload[0] = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                dist.broadcast_object_list(payload, src=0)
                if not payload[0]["ok"]:
                    raise RuntimeError(payload[0]["error"])
            if rank == 0:
                log.append(item)
                if step == 1 or step % 10 == 0 or step == args.updates:
                    print(json.dumps(item), flush=True)
                    write_json(run_dir / "training_log.json", log)
        unchanged_buffers = all(
            torch.equal(buffers_before[n], b) for n, b in model.encoder.named_buffers()
        )
        frozen_unchanged = True
        
        from safetensors.torch import load_file

        base = load_file(
            ROOT / "models/pretrained/ct_fm/model.safetensors", device=str(device)
        )
        for name, parameter in model.encoder.named_parameters():
            if not parameter.requires_grad and not torch.equal(
                parameter.detach(), base[name]
            ):
                frozen_unchanged = False
        finite_parameters = (
            torch.stack([torch.isfinite(p).all() for p in model.parameters()])
            .all()
            .item()
        )
        changed = sum(
            not torch.equal(before, after.detach())
            for before, after in zip(initial, trained, strict=True)
        )
        if not all_true(
            unchanged_buffers
            and frozen_unchanged
            and finite_parameters
            and changed > 0,
            device,
        ):
            raise RuntimeError("Failed fixed-buffer, frozen-parameter or update audit")
        local_report = {
            "rank": rank,
            "gpu": torch.cuda.get_device_name(local),
            "changed_trainable_tensors": changed,
            "buffers_unchanged": unchanged_buffers,
            "frozen_parameters_unchanged": frozen_unchanged,
            "finite_parameters": finite_parameters,
            "parameters_match_rank0": True,
            "synchronization_check_steps": synchronization_checks,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(local),
        }
        ranks = [None] * world
        dist.all_gather_object(ranks, local_report)
        if rank == 0:
            summary = {
                "status": "completed_development_only",
                "created_utc": datetime.now(UTC).isoformat(),
                "elapsed_seconds": time.monotonic() - start,
                "config": config,
                "ranks": ranks,
                "best_step": best_step,
                "best_validation_pair_drift": best if best_step is not None else None,
                "validation_eligible_checkpoint": best_step is not None,
                "checkpoint_sha256": sha256(run_dir / "best.pt")
                if best_step is not None
                else None,
                "original_pilot_outputs_modified": False,
                "test_evaluated": False,
                "clinical_validation": False,
            }
            write_json(run_dir / "training_log.json", log)
            write_json(run_dir / "summary.json", summary)
            print(json.dumps(summary), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
