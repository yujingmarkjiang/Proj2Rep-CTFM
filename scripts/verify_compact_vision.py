#!/usr/bin/env python3
"""Compare actual native CT features from full and compact NV checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from compact_nv_vision import load_vision, module_from_path, pooled_features

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package", type=Path, default=ROOT / "models/deployment/lung_compact_v1"
    )
    parser.add_argument(
        "--source", type=Path, default=ROOT / "models/pretrained/nv_reason_ct"
    )
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/model_footprint/compact_vision_parity.json",
    )
    args = parser.parse_args()
    if importlib.metadata.version("transformers") != "5.6.2":
        raise RuntimeError("Use .venv_nv_reason")
    from transformers import AutoModelForImageTextToText

    torch.set_num_threads(4)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    started = time.monotonic()
    sample = json.loads((ROOT / "data/manifests/ct_rate_partial.json").read_text())[
        "records"
    ][0]
    image = ROOT / sample["local_path"]
    processor_module = module_from_path(
        args.source / "processor.py", "source_nv_processor"
    )
    source_loader = processor_module.ImageLoader3D.from_pretrained(
        args.source / "image_processor_3d", local_files_only=True
    )
    original_input = source_loader.load_image(
        str(image), anatomy_region="chest"
    ).unsqueeze(0)
    full, loading = AutoModelForImageTextToText.from_pretrained(
        args.source,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(
        loading.get(k)
        for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    ):
        raise ValueError(f"Full reference load mismatch:{loading}")
    full.requires_grad_(False).eval()
    reference = full.model.vision3d.to(device)
    compact, loader, compact_loading = load_vision(args.package / "nv_vision", device)
    compact_loading = {
        k: sorted(v) if isinstance(v, set) else v for k, v in compact_loading.items()
    }
    compact_input = loader.load_image(str(image), anatomy_region="chest").unsqueeze(0)
    if not torch.equal(original_input, compact_input):
        raise ValueError("Native input preprocessing differs")
    tensor = original_input.to(device, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = reference(tensor)
        actual = compact(tensor)
    torch.cuda.synchronize(device)
    max_abs = float((expected.float() - actual.float()).abs().max())
    exact = torch.equal(expected, actual)
    expected_pooled, actual_pooled = pooled_features(expected), pooled_features(actual)
    buffers = []
    rb = dict(reference.named_buffers())
    cb = dict(compact.named_buffers())
    for name, value in rb.items():
        buffers.append(
            {
                "name": name,
                "reference_dtype": str(value.dtype),
                "compact_dtype": str(cb[name].dtype),
                "exact": torch.equal(value, cb[name]),
            }
        )
    result = {
        "status": "passed" if exact else "failed",
        "checked_utc": datetime.now(UTC).isoformat(),
        "source_checkpoint": str(args.source),
        "compact_package": str(args.package),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "input": {
            "path": sample["local_path"],
            "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            "shape": list(tensor.shape),
            "preprocessing_exact": True,
        },
        "strict_reference_load": True,
        "strict_compact_load": True,
        "compact_loading": compact_loading,
        "reference_vision_parameters": sum(p.numel() for p in reference.parameters()),
        "compact_vision_parameters": sum(p.numel() for p in compact.parameters()),
        "token_shape": list(expected.shape),
        "exact_native_tokens": exact,
        "maximum_absolute_token_difference": max_abs,
        "exact_pooled_features": torch.equal(expected_pooled, actual_pooled),
        "maximum_absolute_pooled_difference": float(
            (expected_pooled - actual_pooled).abs().max()
        ),
        "buffers": buffers,
        "elapsed_seconds": time.monotonic() - started,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "buffers"}, indent=2))
    if not exact:
        raise ValueError(
            "Compact native vision tokens differ from full reference; see parity report"
        )


if __name__ == "__main__":
    main()
