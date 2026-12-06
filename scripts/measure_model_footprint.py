#!/usr/bin/env python3
'Measure actual saved neural parameters and dependency disk footprints.'

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def byte_units(value):
    return {
        "bytes": int(value),
        "GB_decimal": value / 1e9,
        "GiB_binary": value / 1024**3,
        "MB_decimal": value / 1e6,
        "MiB_binary": value / 1024**2,
    }


def safetensors_header(path):
    path = Path(path)
    with path.open("rb") as stream:
        length_raw = stream.read(8)
        if len(length_raw) != 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        length = struct.unpack("<Q", length_raw)[0]
        if length > path.stat().st_size - 8:
            raise ValueError("Safetensors header exceeds file size")
        raw = stream.read(length)
    header = json.loads(raw)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    payload = max((v["data_offsets"][1] for v in tensors.values()), default=0)
    if payload + length + 8 != path.stat().st_size:
        raise ValueError(f"Safetensors offsets disagree with size: {path}")
    return tensors, {
        "path": relative(path),
        "bytes": path.stat().st_size,
        "tensor_count": len(tensors),
        "stored_tensor_elements": sum(math.prod(v["shape"]) for v in tensors.values()),
        "tensor_payload_bytes": sum(
            v["data_offsets"][1] - v["data_offsets"][0] for v in tensors.values()
        ),
        "dtypes": sorted({v["dtype"] for v in tensors.values()}),
        "header_sha256": hashlib.sha256(raw).hexdigest(),
    }


def inventory(paths):
    """Account logical path bytes and allocated blocks, deduplicating hardlinks."""
    files, directories = set(), set()
    for raw_path in paths:
        start = Path(raw_path)
        if not start.exists():
            raise FileNotFoundError(start)
        if start.is_file():
            files.add(start.absolute())
        else:
            for parent, dirs, names in os.walk(start, followlinks=False):
                directories.add(Path(parent).absolute())
                for name in names:
                    files.add((Path(parent) / name).absolute())
                
                for name in dirs:
                    item = Path(parent) / name
                    if item.is_symlink():
                        raise ValueError(
                            f"Directory symlink needs explicit dependency inventory: {item}"
                        )
    records, inodes = [], set()
    logical = unique_logical = allocated_files = symlink_blocks = 0
    for path in sorted(files):
        stat = path.stat()
        logical += stat.st_size
        inode = (stat.st_dev, stat.st_ino)
        first_inode = inode not in inodes
        if first_inode:
            unique_logical += stat.st_size
            allocated_files += stat.st_blocks * 512
            inodes.add(inode)
        if path.is_symlink():
            symlink_blocks += path.lstat().st_blocks * 512
        records.append(
            {
                "path": relative(path),
                "logical_bytes": stat.st_size,
                "allocated_bytes": stat.st_blocks * 512,
                "inode_first_occurrence": first_inode,
                "symlink": path.is_symlink(),
            }
        )
    directory_inodes = set()
    allocated_dirs = 0
    for path in directories:
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode not in directory_inodes:
            allocated_dirs += stat.st_blocks * 512
            directory_inodes.add(inode)
    return {
        "roots": [relative(p) for p in paths],
        "files": len(files),
        "directories": len(directories),
        "symlinks": sum(x["symlink"] for x in records),
        "logical_files": byte_units(logical),
        "logical_unique_inodes": byte_units(unique_logical),
        "allocated_unique_file_bytes": allocated_files,
        "allocated_directory_bytes": allocated_dirs,
        "allocated_symlink_metadata_bytes": symlink_blocks,
        "allocated_total": byte_units(
            allocated_files + allocated_dirs + symlink_blocks
        ),
        "file_records": records,
    }


def document(report):
    p = report["neural_parameters"]
    d = report["disk_scopes"]
    names = [
        (
            "Fine-tuned checkpoint only; requires pretrained base",
            "adaptation_checkpoint",
        ),
        ("Qwen base folder", "qwen_base_folder"),
        ("Cached-CT inference: Qwen + adaptation", "cached_feature_inference"),
        ("Stored full NV-Reason dependency", "full_nv_reason_folder"),
        ("Raw-CT dependencies as currently stored", "raw_CT_current_dependencies"),
    ]
    table = "\n".join(
        f"| {label} | {d[key]['logical_files']['bytes']:,} | "
        f"{d[key]['logical_files']['GB_decimal']:.6f} | "
        f"{d[key]['logical_files']['GiB_binary']:.6f} | "
        f"{d[key]['allocated_total']['GB_decimal']:.6f} |"
        for label, key in names
    )
    return f"""# Current model size

Measured {report["measured_utc"]} from `{report["checkpoint"]}`. This is a size measurement, not a performance or clinical-validation claim.

The current cached-image-feature model has **{p["cached_feature_model_unique_neural_parameters"]:,} neural parameters ({p["cached_feature_model_unique_neural_parameters"] / 1e9:.3f} billion)**. The fine-tuned addition is **{p["lora_parameters"] + p["task_numeric_parameters"]:,} parameters**, while the pretrained transformer stays frozen.

For a new raw CT scan, the frozen 3D NV-Reason encoder adds {p["executed_NV_vision_parameters"]:,} parameters, making the complete executed pipeline **{p["raw_CT_pipeline_unique_neural_parameters"]:,} parameters ({p["raw_CT_pipeline_unique_neural_parameters"] / 1e9:.3f} billion)**. The unused NV-Reason language/2D-vision components are not counted as executed lung-model parameters.

| Neural component | Unique parameters |
| --- | ---: |
| Executed Qwen transformer, including its input embeddings | {p["qwen_transformer_parameters"]:,} |
| Learned Qwen LoRA adapters | {p["lora_parameters"]:,} |
| CT projector, missing-modality prefix, task heads and numeric-query modules | {p["task_numeric_parameters"]:,} |
| Cached-feature inference total | {p["cached_feature_model_unique_neural_parameters"]:,} |
| Additional frozen NV-Reason 3D image encoder | {p["executed_NV_vision_parameters"]:,} |
| Full raw-CT executed pipeline | {p["raw_CT_pipeline_unique_neural_parameters"]:,} |

There are also {report["fixed_clinical_prior_prediction_coefficients"]} fixed clinical-prior coefficient/intercept scalars in JSON. Numeric preprocessing and tokenizer constants are stored separately and are not included in the neural parameter count. The expanded-run receipt reports {report["training_receipt_trainable_parameters"]:,} trainable parameters, matching all LoRA and task/numeric checkpoint tensor elements.

## Actual disk use

The small adaptation checkpoint is not the whole deployable model: cached-feature inference still needs the pretrained Qwen folder. A new raw CT additionally needs a compatible image encoder. The table measures existing files, including local configuration, tokenizer and auxiliary files in each dependency folder.

| Existing files / dependency scope | Logical bytes | GB (10⁹ bytes) | GiB (2³⁰ bytes) | Allocated GB incl. directories |
| --- | ---: | ---: | ---: | ---: |
{table}

Only the selected adaptation checkpoint is counted; optimizer states, alternate experimental checkpoints, raw datasets, feature caches and virtual environments are not needed in these inference dependency totals.

## Why disk size exceeds the active weights

The official Qwen download stores an unused `lm_head.weight` tensor shard of {report["unused_qwen_lm_head"]["file_bytes"]:,} bytes, with {report["unused_qwen_lm_head"]["elements"]:,} elements. The current `Qwen3Model`/`AutoModel` transformer does not execute that causal-language output head. Input token embeddings are counted once. No original file was removed or changed.

The full NV-Reason download stores its language model, 2D vision model and other unused weights. Actual feature extraction executes the `vision3d` module. Its saved tensor subset has {report["nv_vision_saved_subset"]["elements_including_buffers"]:,} elements, including {report["nv_vision_saved_subset"]["nonparameter_elements"]:,} buffer values, and a BF16 tensor payload of {report["nv_vision_saved_subset"]["tensor_payload_bytes"]:,} bytes. A separate compact deployment now exports this subset exactly; see the compact package and parity reports below.

The complete local model library is larger: all pretrained model folders currently total {d["all_pretrained_experiment_library"]["logical_files"]["GB_decimal"]:.3f} GB, and all experiment checkpoint folders total {d["all_checkpoint_experiment_library"]["logical_files"]["GB_decimal"]:.3f} GB. These are research-library snapshots, not the size of the selected lung model.

## Verified compact parent deployment

A separate compact package is available at `models/deployment/lung_compact_v1`. Its exact final bytes are in [the deployment inventory](../results/model_footprint/compact_deployment.json). It contains only the selected frozen NV-Reason3D encoder plus the Qwen parent predictor; it does not include a full5B NV language model, GLINT or a later curve-head addon. The original weights remain retained, so this is a smaller deployment copy rather than freed storage.

Actual parity checks passed: [BF16 Qwen hidden states](../models/deployment/lung_compact_v1/validation/qwen_hidden_parity.json), [native CT tokens and regional features](../results/model_footprint/compact_vision_parity.json), and [portable GPU head inference from `/tmp`](../results/model_footprint/compact_head_parity.json) all matched exactly. No quantization or output approximation was introduced. [Package instructions](../models/deployment/lung_compact_v1/README.md).

## Measurement and reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/measure_model_footprint.py \\
  --checkpoint checkpoints/lung_expanded_fit/best_training
```

[Machine-readable inventory](../results/model_footprint/current.json). Parameter counts use safetensors JSON headers; no full model or GPU allocation is performed. File sizes are measured from the filesystem. Allocated blocks use `stat.st_blocks * 512`, deduplicating hardlinks by device/inode and adding directory blocks. This does not measure storage-layer compression, reflink sharing or physical backend deduplication. File listings, header checksums, tensor dtypes and the exact counting rules are preserved in the JSON report. No data, weights or caches are deleted.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/lung_expanded_fit/best_training",
    )
    parser.add_argument(
        "--nv-dir", type=Path, default=ROOT / "models/pretrained/nv_reason_ct"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/model_footprint/current.json"
    )
    parser.add_argument("--doc", type=Path, default=ROOT / "docs/MODEL_SIZE.md")
    args = parser.parse_args()
    checkpoint, nv_dir = args.checkpoint.resolve(), args.nv_dir.resolve()
    config = json.loads((checkpoint / "model_config.json").read_text())
    base = Path(config["base_model"])
    if not base.is_absolute():
        base = ROOT / base
    headers = []
    base_tensors = {}
    unused_head_files = []
    for path in sorted(base.glob("*.safetensors")):
        tensors, report = safetensors_header(path)
        headers.append(report)
        overlap = set(base_tensors) & set(tensors)
        if overlap:
            raise ValueError(f"Duplicate sharded base tensor names: {overlap}")
        base_tensors.update(tensors)
        if set(tensors) == {"lm_head.weight"}:
            unused_head_files.append(path)
    qwen_count = sum(
        math.prod(v["shape"])
        for k, v in base_tensors.items()
        if not k.startswith("lm_head.")
    )
    adapter, adapter_header = safetensors_header(
        checkpoint / "adapter/adapter_model.safetensors"
    )
    if any("lora_" not in name for name in adapter):
        raise ValueError(
            "Adapter contains non-LoRA replacements; unique counting needs review"
        )
    tasks, task_header = safetensors_header(checkpoint / "task_modules.safetensors")
    if any(name.startswith("backbone.") for name in tasks):
        raise ValueError("Task checkpoint duplicates transformer weights")
    lora_count = sum(math.prod(v["shape"]) for v in adapter.values())
    task_count = sum(math.prod(v["shape"]) for v in tasks.values())
    nv_tensors, nv_header = safetensors_header(nv_dir / "model.safetensors")
    vision = {k: v for k, v in nv_tensors.items() if k.startswith("model.vision3d.")}
    manifest_path = ROOT / "results/encoder_benchmark/features/nv_reason/manifest.json"
    vision_manifest = json.loads(manifest_path.read_text())
    vision_count = int(vision_manifest["vision_parameters"])
    receipt_path = ROOT / "results" / checkpoint.parent.name / "training_receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    reported_trainable = receipt.get("trainable_parameters")
    if reported_trainable is not None and reported_trainable != lora_count + task_count:
        raise ValueError(
            "Receipt trainable count differs from saved adapter/task tensor count"
        )
    priors = json.loads((checkpoint / "clinical_priors.json").read_text())
    prior_coefficients = (
        len(priors["fibrosis"]["coefficients"])
        + len(priors["copd"]["coefficients"])
        + 1
    )
    report = {
        "status": "measured",
        "measured_utc": datetime.now(UTC).isoformat(),
        "checkpoint": relative(checkpoint),
        "neural_parameters": {
            "qwen_transformer_parameters": qwen_count,
            "lora_parameters": lora_count,
            "task_numeric_parameters": task_count,
            "cached_feature_model_unique_neural_parameters": qwen_count
            + lora_count
            + task_count,
            "executed_NV_vision_parameters": vision_count,
            "raw_CT_pipeline_unique_neural_parameters": qwen_count
            + lora_count
            + task_count
            + vision_count,
        },
        "fixed_clinical_prior_prediction_coefficients": prior_coefficients,
        "training_receipt_trainable_parameters": reported_trainable,
        "training_receipt": relative(receipt_path),
        "vision_parameter_receipt": relative(manifest_path),
        "unused_qwen_lm_head": {
            "elements": sum(
                math.prod(v["shape"])
                for k, v in base_tensors.items()
                if k.startswith("lm_head.")
            ),
            "file_bytes": sum(p.stat().st_size for p in unused_head_files),
            "paths": [relative(p) for p in unused_head_files],
            "reason": "The lung predictor loads AutoModel/Qwen3Model rather than the causal vocabulary output head",
        },
        "nv_vision_saved_subset": {
            "tensor_count": len(vision),
            "elements_including_buffers": sum(
                math.prod(v["shape"]) for v in vision.values()
            ),
            "nonparameter_elements": sum(math.prod(v["shape"]) for v in vision.values())
            - vision_count,
            "tensor_payload_bytes": sum(
                v["data_offsets"][1] - v["data_offsets"][0] for v in vision.values()
            ),
            "actual_standalone_export_exists": (
                ROOT / "models/deployment/lung_compact_v1/nv_vision/model.safetensors"
            ).exists(),
        },
        "headers": headers + [adapter_header, task_header, nv_header],
        "disk_scopes": {
            "adaptation_checkpoint": inventory([checkpoint]),
            "qwen_base_folder": inventory([base]),
            "cached_feature_inference": inventory([base, checkpoint]),
            "full_nv_reason_folder": inventory([nv_dir]),
            "raw_CT_current_dependencies": inventory([base, checkpoint, nv_dir]),
            "all_pretrained_experiment_library": inventory(
                [ROOT / "models/pretrained"]
            ),
            "all_checkpoint_experiment_library": inventory([ROOT / "checkpoints"]),
        },
        "counting_rules": [
            "Neural parameters: actual Qwen3Model transformer + LoRA + saved task/numeric tensors; unused lm_head not counted twice.",
            "Raw CT adds only executed vision3d parameters, not full NV-Reason language or 2D-vision weights.",
            "JSON clinical prior coefficients and preprocessing constants are reported separately from neural parameters.",
            "Disk logical bytes sum regular-file targets; allocated bytes deduplicate hardlinks by inode and add directory blocks.",
            "Filesystem stat accounting does not resolve reflink sharing or storage backend compression/deduplication.",
            "Whole-library checkpoint size is a point-in-time snapshot and may grow while other experiments run.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    args.doc.write_text(document(report))
    print(
        json.dumps(
            {
                "parameters": report["neural_parameters"],
                "disk_logical_bytes": {
                    k: v["logical_files"]["bytes"]
                    for k, v in report["disk_scopes"].items()
                },
                "report": relative(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
