#!/usr/bin/env python3
'Extract frozen published NV-Reason-CT vision features without a text forward.'

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from nv_reason_ct_infer import MODEL_DIR, REVISION, ROOT, save, sha256, verify_snapshot

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"


def frozen_state_digest(module):
    """Checksum every named parameter and buffer, including runtime buffers."""
    import hashlib

    digest = hashlib.sha256()
    counts = {}
    for kind, entries in (
        ("parameter", module.named_parameters(remove_duplicate=False)),
        ("buffer", module.named_buffers(remove_duplicate=False)),
    ):
        counts[kind] = 0
        for name, value in entries:
            digest.update((kind + ":" + name).encode())
            digest.update(str(value.dtype).encode())
            digest.update(json.dumps(list(value.shape)).encode())
            raw = (
                value.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy()
            )
            digest.update(memoryview(raw))
            counts[kind] += 1
    return {"sha256": digest.hexdigest(), "named_tensor_counts": counts}


def pool_grid_features(tokens, grid=(24, 24, 24)):
    'Return FP32 global and global-plus-eight-region visual-token averages.'
    if len(grid) != 3 or any(int(size) != size or size < 2 for size in grid):
        raise ValueError("Regional pooling requires three integer grid sizes >=2")
    grid = tuple(int(size) for size in grid)
    if tokens.ndim == 3 and tokens.shape[0] == 1:
        tokens = tokens[0]
    if tokens.ndim != 2 or tokens.shape[0] != int(np.prod(grid)) or tokens.shape[1] < 1:
        raise ValueError("Visual token count/shape differs from the declared grid")
    if not torch.isfinite(tokens).all().item():
        raise ValueError("Nonfinite visual tokens")
    volume = tokens.float().reshape(*grid, tokens.shape[-1])
    global_features = volume.mean(dim=(0, 1, 2))
    regions = []
    boundaries = [[(0, size // 2), (size // 2, size)] for size in grid]
    for z0, z1 in boundaries[0]:
        for y0, y1 in boundaries[1]:
            for x0, x1 in boundaries[2]:
                regions.append(volume[z0:z1, y0:y1, x0:x1].mean(dim=(0, 1, 2)))
    pooled = torch.cat([global_features, *regions])
    if not torch.isfinite(pooled).all().item():
        raise ValueError("Nonfinite pooled visual features")
    return global_features, pooled


def validate_records(manifest):
    records = manifest["records"]
    if not records:
        raise ValueError("No native CT records")
    seen = set()
    for record in records:
        patient = str(record["patient_id"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", patient) or patient in {".", ".."}:
            raise ValueError("Unsafe patient identifier")
        if patient in seen:
            raise ValueError("Duplicate patient in native CT manifest")
        seen.add(patient)
        if not re.fullmatch(r"[a-f0-9]{64}", str(record["nifti_sha256"])):
            raise ValueError("Missing/invalid native CT SHA-256")
    return sorted(records, key=lambda row: row["patient_id"])


def prepare_volume(record, loader):
    started = time.perf_counter()
    path = Path(record["nifti_path"])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve(strict=True)
    if not path.is_relative_to(ROOT) or not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError("Expected a project-local native NIfTI CT")
    if sha256(path) != record["nifti_sha256"]:
        raise ValueError(f"Native CT hash mismatch: {record['patient_id']}")
    image = loader.load_image(str(path), anatomy_region="chest")
    if image.shape != (1, 192, 192, 192):
        raise ValueError("Native processor produced unexpected volume shape")
    if (
        not torch.isfinite(image).all().item()
        or image.min().item() < -1.001
        or image.max().item() > 1.001
    ):
        raise ValueError("Native processor produced invalid HU-scaled input")
    return image.unsqueeze(0), {
        "patient_id": record["patient_id"],
        "nifti_path": str(path.relative_to(ROOT)),
        "nifti_sha256": record["nifti_sha256"],
        "processed_shape": [1, 1, 192, 192, 192],
        "processed_min": image.min().item(),
        "processed_max": image.max().item(),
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
        default=ROOT / "results/encoder_benchmark/features/nv_reason",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-patients", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if importlib.metadata.version("transformers") != "5.6.2":
        parser.error("Use the publisher-compatible .venv_nv_reason environment")
    if args.max_patients is not None and args.max_patients < 1:
        parser.error("max-patients must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        parser.error("Use a new output directory or explicitly resume")
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    source_manifest_sha = sha256(args.manifest)
    source = json.loads(args.manifest.read_text())
    records = validate_records(source)
    if args.max_patients is not None:
        records = records[: args.max_patients]
    snapshot = verify_snapshot()
    started = time.perf_counter()
    print(
        json.dumps(
            {
                "event": "loading_full_checkpoint",
                "patients": len(records),
                "revision": REVISION,
            }
        ),
        flush=True,
    )
    model, loading = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    loading = {
        name: sorted(value) if isinstance(value, set) else value
        for name, value in loading.items()
    }
    if any(
        loading.get(name)
        for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(
            f"Full checkpoint failed strict architecture loading: {loading}"
        )
    model.requires_grad_(False)
    model.eval()
    vision = model.model.vision3d
    
    
    vision.to(device)
    processor = AutoProcessor.from_pretrained(
        MODEL_DIR, local_files_only=True, trust_remote_code=True
    )
    loader = processor.image_processor_3d
    if (
        tuple(loader.spatial_size) != (192, 192, 192)
        or tuple(loader.final_grid_size) != (24, 24, 24)
        or tuple(loader.pixdim) != (2.0, 2.0, 2.0)
    ):
        raise ValueError("Publisher native 3D preprocessing configuration changed")
    if any(parameter.requires_grad for parameter in model.parameters()) or any(
        module.training for module in model.modules()
    ):
        raise ValueError("Expected a fully frozen evaluation-mode model")
    before = frozen_state_digest(model)
    load_seconds = time.perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_manifest = args.output_dir / "manifest.json"
    prior = (
        json.loads(target_manifest.read_text())
        if args.resume and target_manifest.exists()
        else None
    )
    if prior is not None and (
        prior.get("source_manifest_sha256") != source_manifest_sha
        or prior.get("revision") != REVISION
    ):
        raise ValueError("Resume provenance differs from the current source/model")
    cached = {r["patient_id"]: r for r in prior["records"]} if prior else {}
    output = []
    report = {
        "status": "running",
        "encoder": "nv_reason_ct_published_projected_vision",
        "repo": snapshot["repo"],
        "revision": REVISION,
        "checkpoint_sha256": sha256(MODEL_DIR / "model.safetensors"),
        "checkpoint_architecture_load": loading,
        "full_model_parameters": sum(p.numel() for p in model.parameters()),
        "vision_parameters": sum(p.numel() for p in vision.parameters()),
        "trainable_parameters": 0,
        "source_manifest_sha256": source_manifest_sha,
        "records": output,
        "features_dim": 23040,
        "global_features_dim": 2560,
        "pooling": "global mean then fixed 2x2x2 region means in Z,Y,X order",
        "native_visual_grid": [24, 24, 24],
        "visual_tokens": 13824,
        "preprocessing": "Publisher ImageLoader3D: LPS orientation, 2mm spacing, anatomy_region chest,192cube,HU[-1000,1000]/1000",
        "text_forward_executed": False,
        "text_or_reports_used_as_features": False,
        "clinical_outcomes_read": False,
        "clinical_validation": False,
        "frozen_state_before": before,
        "load_seconds": load_seconds,
        "script_sha256": sha256(Path(__file__)),
        "environment": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "timm",
                "dynamic-network-architectures",
                "monai",
            )
        },
    }
    save(target_manifest, report)
    pending = []
    for record in records:
        old = cached.get(record["patient_id"])
        if old is None:
            pending.append(record)
            continue
        for path_key, hash_key, expected_shape in (
            ("features_path", "features_sha256", (23040,)),
            ("global_features_path", "global_features_sha256", (2560,)),
        ):
            path = ROOT / old[path_key]
            array = np.load(path, allow_pickle=False)
            if (
                sha256(path) != old[hash_key]
                or array.shape != expected_shape
                or not np.isfinite(array).all()
            ):
                raise ValueError("Cached NV features failed resume integrity checks")
        if old["nifti_sha256"] != record["nifti_sha256"]:
            raise ValueError("Cached features use a different CT source")
        output.append(old)
    extraction_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    if pending:
        
        
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(prepare_volume, pending[0], loader)
            for index, record in enumerate(pending):
                pixels, receipt = future.result()
                if index + 1 < len(pending):
                    future = pool.submit(prepare_volume, pending[index + 1], loader)
                pixels = pixels.to(device=device, dtype=vision.dtype)
                infer_start = time.perf_counter()
                with torch.inference_mode():
                    tokens = vision(pixels)
                    if tokens.shape != (13824, 2560):
                        raise ValueError(
                            f"Unexpected published projected visual grid: {tokens.shape}"
                        )
                    global_features, pooled = pool_grid_features(tokens)
                torch.cuda.synchronize(device)
                receipt["vision_seconds"] = time.perf_counter() - infer_start
                patient = record["patient_id"]
                pooled_path = args.output_dir / f"{patient}.npy"
                global_path = args.output_dir / f"{patient}_global.npy"
                np.save(pooled_path, pooled.cpu().numpy())
                np.save(global_path, global_features.cpu().numpy())
                receipt.update(
                    features_path=str(pooled_path.resolve().relative_to(ROOT)),
                    features_sha256=sha256(pooled_path),
                    global_features_path=str(global_path.resolve().relative_to(ROOT)),
                    global_features_sha256=sha256(global_path),
                    feature_shape=[23040],
                    global_feature_shape=[2560],
                    all_finite=True,
                )
                output.append(receipt)
                output.sort(key=lambda row: row["patient_id"])
                save(target_manifest, report)
                print(
                    json.dumps(
                        {
                            "event": "patient_encoded",
                            "patient_id": patient,
                            "completed": len(output),
                            "total": len(records),
                            "vision_seconds": receipt["vision_seconds"],
                            "preprocess_seconds": receipt["preprocess_seconds"],
                        }
                    ),
                    flush=True,
                )
                del pixels, tokens, pooled, global_features
    after = frozen_state_digest(model)
    if after != before or any(
        parameter.grad is not None for parameter in model.parameters()
    ):
        raise ValueError(
            "Frozen NV-Reason-CT weights/buffers changed or gradients accumulated"
        )
    verify_snapshot()
    if sha256(args.manifest) != source_manifest_sha:
        raise ValueError("Native input manifest changed during extraction")
    report.update(
        status="passed_frozen_vision_extraction",
        created_utc=datetime.now(UTC).isoformat(),
        patients=len(output),
        frozen_state_after=after,
        encoder_parameters_and_buffers_unchanged=True,
        encoder_trainable_parameters=0,
        parameter_gradients_absent=True,
        extraction_seconds=time.perf_counter() - extraction_started,
        peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(device),
        gpu=torch.cuda.get_device_name(device),
        on_disk_checkpoint_unchanged=True,
        limitations=[
            "Fixed-region pooling is not anatomical lung/lobar segmentation.",
            "Native anatomy-aware crop may not cover all abnormal regions; crop quality is not expert-adjudicated.",
            "Benchmark development cohort has previously evaluated public patients; no unseen external or clinical validation claim.",
        ],
    )
    save(target_manifest, report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "patients",
                    "features_dim",
                    "extraction_seconds",
                    "peak_allocated_gpu_bytes",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
