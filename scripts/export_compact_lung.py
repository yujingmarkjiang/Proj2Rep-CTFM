#!/usr/bin/env python3
'Export a functional compact lung-model package without touching originals.'

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from measure_model_footprint import inventory, safetensors_header

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    expected = sha(source)
    if sha(target) != expected:
        raise ValueError(f"Copy checksum mismatch: {target}")
    return {
        "source": str(source.relative_to(ROOT)),
        "target": str(target),
        "bytes": target.stat().st_size,
        "sha256": expected,
        "exact_copy": True,
    }


def qwen_parity(source, exported):
    import torch
    from transformers import AutoModel

    torch.set_num_threads(8)
    ids = torch.tensor(
        [[151643, 1212, 30, 456, 789, 151645], [151643, 1711, 93, 124, 658, 151645]]
    )
    mask = torch.ones_like(ids)
    outputs, loading = [], []
    started = time.monotonic()
    for directory in [source, exported]:
        model, info = AutoModel.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        info = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
        unexpected = [
            x for x in info.get("unexpected_keys", []) if x != "lm_head.weight"
        ]
        if (
            info.get("missing_keys")
            or info.get("mismatched_keys")
            or unexpected
            or info.get("error_msgs")
        ):
            raise ValueError(f"Qwen export failed strict transformer load: {info}")
        model.eval().requires_grad_(False)
        with torch.inference_mode():
            outputs.append(
                model(
                    input_ids=ids, attention_mask=mask, use_cache=False
                ).last_hidden_state.float()
            )
        loading.append(info)
        del model
        gc.collect()
    exact = torch.equal(outputs[0], outputs[1])
    maximum = float((outputs[0] - outputs[1]).abs().max())
    if not exact:
        raise ValueError(f"Compact Qwen hidden states differ: {maximum}")
    return {
        "status": "passed",
        "device": "cpu",
        "dtype": "BF16",
        "actual_forward_executed": True,
        "input_shape": list(ids.shape),
        "output_shape": list(outputs[0].shape),
        "exact_hidden_states": exact,
        "max_absolute_difference": maximum,
        "loading": loading,
        "elapsed_seconds": time.monotonic() - started,
    }


def export(source_checkpoint, destination, skip_qwen_parity=False):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    destination = destination.resolve()
    source_checkpoint = source_checkpoint.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Choose a new empty deployment destination")
    config = json.loads((source_checkpoint / "model_config.json").read_text())
    base = Path(config["base_model"]).resolve()
    nv_source = ROOT / "models/pretrained/nv_reason_ct"
    if not destination.is_relative_to(ROOT / "models/deployment"):
        raise ValueError("Compact exports must stay under models/deployment")
    destination.mkdir(parents=True)
    qwen = destination / "qwen"
    qwen.mkdir()
    copied = []
    active = []
    for source in sorted(base.glob("*.safetensors")):
        tensors, _ = safetensors_header(source)
        if set(tensors) == {"lm_head.weight"}:
            continue
        active.append(source)
    if len(active) != 1:
        raise ValueError(
            "This export expects the verified one-shard Qwen transformer layout"
        )
    copied.append(copy_verified(active[0], qwen / "model.safetensors"))
    for source in base.iterdir():
        if (
            source.is_file()
            and source.suffix != ".safetensors"
            and source.name != "model.safetensors.index.json"
        ):
            copied.append(copy_verified(source, qwen / source.name))
    qwen_config = json.loads((qwen / "config.json").read_text())
    qwen_config["architectures"] = ["Qwen3Model"]
    save(qwen / "config.json", qwen_config)
    checkpoint = destination / "checkpoint"
    shutil.copytree(source_checkpoint, checkpoint)
    for source in source_checkpoint.rglob("*"):
        if source.is_file() and sha(source) != sha(
            checkpoint / source.relative_to(source_checkpoint)
        ):
            raise ValueError("Copied task checkpoint differs from source")
    deployed_config = dict(
        config,
        base_model="../qwen",
        deployment_source_checkpoint=str(source_checkpoint),
        deployment_training_fit_selected=source_checkpoint.name == "best_training",
    )
    save(checkpoint / "model_config.json", deployed_config)
    adapter_config_path = checkpoint / "adapter/adapter_config.json"
    adapter_config = json.loads(adapter_config_path.read_text())
    adapter_config["base_model_name_or_path"] = "../../qwen"
    save(adapter_config_path, adapter_config)
    vision = destination / "nv_vision"
    vision.mkdir()
    for name in [
        "model.py",
        "processor.py",
        "config.json",
        "LICENSE",
        "README.md",
        "requirements.txt",
    ]:
        copied.append(copy_verified(nv_source / name, vision / name))
    shutil.copytree(nv_source / "image_processor_3d", vision / "image_processor_3d")
    source_header, _ = safetensors_header(nv_source / "model.safetensors")
    names = sorted(k for k in source_header if k.startswith("model.vision3d."))
    tensors = {}
    with safe_open(
        nv_source / "model.safetensors", framework="pt", device="cpu"
    ) as reader:
        for name in names:
            tensors[name.removeprefix("model.vision3d.")] = reader.get_tensor(
                name
            ).contiguous()
    save_file(
        tensors,
        str(vision / "model.safetensors"),
        metadata={
            "source": "nvidia/NV-Reason-CT",
            "source_revision": "386b93e034983f6c1fc841a43833a1b6a0cd9c13",
            "selection": "model.vision3d.* only; prefix removed; original tensors unchanged",
        },
    )
    equality = []
    with (
        safe_open(
            nv_source / "model.safetensors", framework="pt", device="cpu"
        ) as upstream,
        safe_open(
            vision / "model.safetensors", framework="pt", device="cpu"
        ) as compact,
    ):
        for name in names:
            equal = torch.equal(
                upstream.get_tensor(name),
                compact.get_tensor(name.removeprefix("model.vision3d.")),
            )
            if not equal:
                raise ValueError(f"Vision tensor changed: {name}")
            equality.append(
                {
                    "source": name,
                    "exported": name.removeprefix("model.vision3d."),
                    "exact": True,
                }
            )
    del tensors
    gc.collect()
    
    shutil.copytree(
        ROOT / "src/lungct",
        destination / "src/lungct",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for name in ["clinical_fusion.py", "shared_llm.py"]:
        path = destination / "src/lungct" / name
        body = path.read_text()
        body = body.replace(
            'config["base_model"],',
            '(str((directory / config["base_model"]).resolve()) if not Path(config["base_model"]).is_absolute() else config["base_model"]),',
        )
        path.write_text(body)
    scripts = destination / "scripts"
    scripts.mkdir()
    for name in [
        "predict_lung_expanded.py",
        "predict_shared_lung.py",
        "prepare_shared_lung.py",
    ]:
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    path = scripts / "predict_lung_expanded.py"
    body = path.read_text().replace(
        'ROOT / "checkpoints/lung_expanded_fit/best_training"', 'ROOT / "checkpoint"'
    )
    body = body.replace(
        'config["base_model"], local_files_only=True',
        'str((args.checkpoint / config["base_model"]).resolve()), local_files_only=True',
    )
    body = body.replace(
        'args.checkpoint.name == "best_training"',
        'config.get("deployment_training_fit_selected", args.checkpoint.name == "best_training")',
    )
    path.write_text(body)
    shutil.copy2(ROOT / "scripts/compact_nv_vision.py", vision / "compact_nv_vision.py")
    shutil.copy2(ROOT / "scripts/encode_compact_ct.py", vision / "encode_ct.py")
    examples = destination / "examples"
    examples.mkdir()
    for name in ["comet_input.json", "tcga_input.json"]:
        shutil.copy2(ROOT / "results/lung_expanded_fit/demos" / name, examples / name)
    (destination / "requirements-qwen.txt").write_text(
        "torch\ntransformers==5.23.0\npeft==0.21.3\nsafetensors\nnumpy\npandas\nscipy\n"
    )
    readme = f"""# Compact lung-model deployment

This is a transformer-only Qwen predictor plus a selectively exported NV-Reason3Dencoder. Original pretrained downloads and fitted checkpoints were retained. The package does not contain NV-Reason language/2Dvision weights, Qwen causal-vocabulary output weights, optimizerstates, trainingdatasets or featurecaches.

Clinical inference from baseline records or cached CT features uses the main compatible environment (Transformers5.23/PEFT). Paths inside `checkpoint/model_config.json` are relative and resolved against that file by the package-local loader. From any working directory:

```bash
/path/to/main/python {scripts}/predict_lung_expanded.py --record-json {examples}/comet_input.json --output /tmp/compact_comet.json --device cuda:0
```

RawCT features use the separate publisher-compatible NV environment (Transformers5.6.2,dynamic-network-architectures0.4.3; see `nv_vision/requirements.txt`). No environment is bundled. Supply a NIfTI volume containing physical HU:

```bash
/path/to/nv/python {vision}/encode_ct.py --input scan_in_HU.nii.gz --output /tmp/ct_features.npy --device cuda:0
```

The feature output is the exact global-plus-eight-region9×2560 representation used in training. The small source checkpoint remains deliberately high-fit research; it does not inherit old model calibration or clinical validation. Clinical/GEO/TCGA dataset and upstream Qwen/NV model terms still apply; see copied source licenses and model docs.

Sourcecheckpoint: `{source_checkpoint}`. Export manifest records source/copy checks and modelforwardparity.
"""
    (destination / "README.md").write_text(readme)
    parity = {"status": "not_run"} if skip_qwen_parity else qwen_parity(base, qwen)
    for record in copied:
        actual = sha(record["target"])
        if actual != record["sha256"]:
            if Path(record["target"]) != qwen / "config.json":
                raise ValueError("Unexpected modification of a copied upstream source")
            record.update(
                exact_copy=False,
                exported_sha256=actual,
                transformation="architectures changed from causal LM to Qwen3Model; numerical weights unchanged",
            )
    report = {
        "status": "exported_Qwen_verified_vision_GPU_parity_pending",
        "created_utc": datetime.now(UTC).isoformat(),
        "destination": str(destination.relative_to(ROOT)),
        "source_checkpoint": str(source_checkpoint.relative_to(ROOT)),
        "originals_modified_or_removed": False,
        "copied_files": copied,
        "qwen_transformer_shard_exact_copy": True,
        "qwen_forward_parity": parity,
        "vision_tensors_exactly_equal": equality,
        "vision_tensor_count": len(names),
        "vision_payload_elements": sum(
            __import__("math").prod(source_header[k]["shape"]) for k in names
        ),
        "checkpoint_weight_files_exact_copies": True,
        "package_inventory": inventory([destination]),
        "vision_GPU_parity": "Run scripts/verify_compact_vision.py using .venv_nv_reason after GPU allocation",
    }
    save(destination / "export_manifest.json", report)
    save(ROOT / "results/model_footprint/compact_export.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "destination": str(destination),
                "package_logical_bytes_before_manifest": report["package_inventory"][
                    "logical_files"
                ]["bytes"],
                "qwen_forward_parity": parity,
                "vision_exact_tensors": len(names),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/lung_expanded_fit/best_training",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "models/deployment/lung_compact_v1"
    )
    parser.add_argument("--skip-qwen-parity", action="store_true")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.skip_qwen_parity)


if __name__ == "__main__":
    main()
