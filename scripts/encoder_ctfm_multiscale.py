#!/usr/bin/env python3
'Frozen CT-FM global-128 and 27-tile fixed-region feature extraction.'

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from osic_features import ROOT, digest, resample_spl, save, save_array

STARTS = (0, 32, 64)
TILE_COORDINATES = list(itertools.product(STARTS, repeat=3))
CORNER_INDICES = [
    i for i, coordinate in enumerate(TILE_COORDINATES) if 32 not in coordinate
]


def pool_tile_features(global_features, tile_features):
    """Global128 + tile mean/std + eight non-overlapping corner-tile embeddings."""
    global_features = np.asarray(global_features, dtype=np.float32)
    tile_features = np.asarray(tile_features, dtype=np.float32)
    if global_features.shape != (512,) or tile_features.shape != (27, 512):
        raise ValueError(
            "Expected one global512 and 27 ordered512-dimensional tile features"
        )
    if not np.isfinite(global_features).all() or not np.isfinite(tile_features).all():
        raise ValueError("Nonfinite CT-FM features")
    pooled = np.concatenate(
        (
            global_features,
            tile_features.mean(0),
            tile_features.std(0, ddof=0),
            tile_features[CORNER_INDICES].reshape(-1),
        )
    )
    if pooled.shape != (5632,) or not np.isfinite(pooled).all():
        raise ValueError("Unexpected pooled CT-FM multiscale features")
    return pooled


def initialize_worker(rank, workers):
    
    
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0))
        identity = mp.current_process()._identity  
        ordinal = (identity[-1] - 1) % workers if identity else 0
        os.sched_setaffinity(
            0, {available[(rank * workers + ordinal) % len(available)]}
        )


def prepare_case(record):
    import nibabel as nib

    started = time.perf_counter()
    path = Path(record["nifti_path"])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve(strict=True)
    if not path.is_relative_to(ROOT) or digest(path) != record["nifti_sha256"]:
        raise ValueError("Native CT provenance mismatch")
    image = nib.load(path)
    volume = image.get_fdata(dtype=np.float32)
    affine_lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ image.affine
    cube, geometry = resample_spl(volume, affine_lps, size=128)
    if (
        cube.shape != (128, 128, 128)
        or not np.isfinite(cube).all()
        or cube.min() < 0
        or cube.max() > 1
    ):
        raise ValueError("Invalid physically resampled128-cube")
    return cube, {
        "patient_id": record["patient_id"],
        "nifti_path": str(path.relative_to(ROOT)),
        "nifti_sha256": record["nifti_sha256"],
        "geometry": geometry,
        "preprocess_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "results/osic_native_20261114/manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/encoder_benchmark/features/ctfm_multiscale",
    )
    parser.add_argument("--workers-per-rank", type=int, default=8)
    parser.add_argument("--patient-batch", type=int, default=4)
    parser.add_argument("--tile-batch", type=int, default=64)
    args = parser.parse_args()
    if (
        not 1 <= args.workers_per_rank <= 16
        or min(args.patient_batch, args.tile_batch) < 1
    ):
        parser.error("Positive batches and1..16 CPU workers per rank required")
    import torch
    import torch.distributed as dist
    from ct_pilot import embedding, load_model
    from encoder_nv_reason import frozen_state_digest

    torch.set_num_threads(2)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        occupied = int(args.output_dir.exists() and any(args.output_dir.iterdir()))
        flag = torch.tensor(occupied, device=device)
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item():
            raise ValueError(
                "Use a new output directory; prior feature outputs are preserved"
            )
        source = json.loads(args.manifest.read_text())
        records = sorted(source["records"], key=lambda row: row["patient_id"])
        if not records or len({r["patient_id"] for r in records}) != len(records):
            raise ValueError("Need unique native CT patients")
        if any(
            not str(row["patient_id"]).replace("_", "").isalnum() for row in records
        ):
            raise ValueError("Unsafe patient identifier")
        own = records[rank::world]
        config = {
            "encoder": "ct_fm_multiscale_frozen",
            "global_cube": 128,
            "orientation": "SPL physical bounding box",
            "intensity": "HU[-1024,2048] scaled[0,1]",
            "tile_size": 64,
            "tile_starts": list(STARTS),
            "tiles_per_patient": 27,
            "tile_order": "lexicographic S,P,L starts",
            "corner_indices": CORNER_INDICES,
            "pooling": "global128512 + 27tilemean512 + 27tilestd512 + eightcorner64tile512",
            "features_dim": 5632,
            "global_features_dim": 512,
            "source_manifest_sha256": digest(args.manifest),
            "base_checkpoint_sha256": digest(
                ROOT / "models/pretrained/ct_fm/model.safetensors"
            ),
            "script_sha256": digest(Path(__file__)),
            "resampling_component_sha256": digest(ROOT / "scripts/osic_features.py"),
            "world_size": world,
            "workers_per_rank": args.workers_per_rank,
            "patient_batch": args.patient_batch,
            "tile_batch": args.tile_batch,
            "clinical_outcomes_read": False,
            "clinical_validation": False,
        }
        if (
            config["base_checkpoint_sha256"]
            != "b521ff13764ad0fce67f8ad2e5aa9ccc0823f69e4544b446581d8a2dee686215"
        ):
            raise ValueError("Pinned CT-FM checkpoint changed")
        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            save(args.output_dir / "config.json", config)
        if world > 1:
            dist.barrier()
        started = time.perf_counter()
        output = []
        with ProcessPoolExecutor(
            max_workers=args.workers_per_rank,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(rank, args.workers_per_rank),
        ) as pool:
            prefetch = min(len(own), 2 * args.workers_per_rank)
            futures = {i: pool.submit(prepare_case, own[i]) for i in range(prefetch)}
            next_submit = prefetch
            model = load_model(device).requires_grad_(False).eval()
            before = frozen_state_digest(model)
            torch.cuda.reset_peak_memory_stats(device)
            for first in range(0, len(own), args.patient_batch):
                batch, receipts = [], []
                for index in range(first, min(first + args.patient_batch, len(own))):
                    cube, receipt = futures.pop(index).result()
                    batch.append(cube)
                    receipts.append(receipt)
                    if next_submit < len(own):
                        futures[next_submit] = pool.submit(
                            prepare_case, own[next_submit]
                        )
                        next_submit += 1
                arrays = np.stack(batch)
                infer_started = time.perf_counter()
                with torch.inference_mode():
                    global_features = (
                        embedding(model, torch.from_numpy(arrays[:, None]).to(device))
                        .cpu()
                        .numpy()
                    )
                    tiles = np.stack(
                        [
                            array[s : s + 64, p : p + 64, left : left + 64]
                            for array in arrays
                            for s, p, left in TILE_COORDINATES
                        ]
                    )
                    pieces = []
                    for index in range(0, len(tiles), args.tile_batch):
                        pixels = torch.from_numpy(
                            tiles[index : index + args.tile_batch, None]
                        ).to(device)
                        pieces.append(embedding(model, pixels).cpu().numpy())
                    tile_features = np.concatenate(pieces).reshape(len(arrays), 27, 512)
                infer_seconds = time.perf_counter() - infer_started
                for receipt, global_feature, tile_feature in zip(
                    receipts, global_features, tile_features, strict=True
                ):
                    pooled = pool_tile_features(global_feature, tile_feature)
                    patient = receipt["patient_id"]
                    feature_path = args.output_dir / f"{patient}.npy"
                    global_path = args.output_dir / f"{patient}_global.npy"
                    tile_path = args.output_dir / f"{patient}_tiles.npy"
                    save_array(feature_path, pooled)
                    save_array(global_path, global_feature)
                    save_array(tile_path, tile_feature)
                    receipt.update(
                        features_path=str(feature_path.resolve().relative_to(ROOT)),
                        features_sha256=digest(feature_path),
                        global_features_path=str(
                            global_path.resolve().relative_to(ROOT)
                        ),
                        global_features_sha256=digest(global_path),
                        tile_features_path=str(tile_path.resolve().relative_to(ROOT)),
                        tile_features_sha256=digest(tile_path),
                        feature_shape=[5632],
                        global_feature_shape=[512],
                        all_finite=True,
                        vision_batch_seconds=infer_seconds,
                        vision_batch_patients=len(receipts),
                    )
                    output.append(receipt)
                save(
                    args.output_dir / f"manifest_rank{rank}.json",
                    {"status": "running", "rank": rank, "records": output},
                )
                print(
                    json.dumps(
                        {
                            "event": "ctfm_multiscale_progress",
                            "rank": rank,
                            "completed": len(output),
                            "total": len(own),
                            "batch_seconds": infer_seconds,
                            "seconds": time.perf_counter() - started,
                        }
                    ),
                    flush=True,
                )
            after = frozen_state_digest(model)
            if after != before or any(
                parameter.grad is not None for parameter in model.parameters()
            ):
                raise ValueError(
                    "Frozen CT-FM weights/buffers changed or accumulated gradients"
                )
            audit = {
                "rank": rank,
                "gpu": torch.cuda.get_device_name(device),
                "patients": len(output),
                "frozen_state_before": before,
                "frozen_state_after": after,
                "encoder_parameters_and_buffers_unchanged": True,
                "encoder_trainable_parameters": 0,
                "parameter_gradients_absent": True,
                "seconds": time.perf_counter() - started,
                "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
            }
            save(
                args.output_dir / f"manifest_rank{rank}.json",
                {"status": "passed", "rank": rank, "records": output, "audit": audit},
            )
        if world > 1:
            dist.barrier()
        if rank == 0:
            reports = [
                json.loads((args.output_dir / f"manifest_rank{i}.json").read_text())
                for i in range(world)
            ]
            merged = sorted(
                [record for report in reports for record in report["records"]],
                key=lambda row: row["patient_id"],
            )
            if len(merged) != len(records) or {r["patient_id"] for r in merged} != {
                r["patient_id"] for r in records
            }:
                raise ValueError(
                    "Distributed CT-FM extraction lost/duplicated patients"
                )
            if digest(args.manifest) != config["source_manifest_sha256"]:
                raise ValueError("Native input manifest changed during extraction")
            result = {
                **config,
                "status": "passed_frozen_multiscale_extraction",
                "created_utc": datetime.now(UTC).isoformat(),
                "patients": len(merged),
                "records": merged,
                "ranks": [r["audit"] for r in reports],
                "encoder_parameters_and_buffers_unchanged": True,
                "encoder_trainable_parameters": 0,
                "parameter_gradients_absent": True,
                "limitations": [
                    "128-cube whole-volume resampling still loses native-resolution detail.",
                    "Fixed64tile pooling is not anatomical lung/lobar segmentation.",
                    "Development encoder benchmark only; no unseen external clinical validation.",
                ],
            }
            save(args.output_dir / "manifest.json", result)
            print(
                json.dumps(
                    {
                        "status": result["status"],
                        "patients": len(merged),
                        "features_dim": 5632,
                    }
                ),
                flush=True,
            )
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
