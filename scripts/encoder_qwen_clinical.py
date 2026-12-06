#!/usr/bin/env python3
"""Frozen original Qwen clinical-text features, without downstream task fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.flexible_trajectory_v2 import safe_record


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(
            value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/encoder_benchmark/features/qwen_base_clinical",
    )
    args = parser.parse_args()
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if args.output.exists():
        raise FileExistsError("Choose a fresh feature-bank directory")
    torch.set_num_threads(4)
    sources = [
        ROOT / f"data/processed/shared_lung_v1/{split}.jsonl"
        for split in ["train", "validation"]
    ]
    records = []
    for path in sources:
        split = "train" if path.name == "train.jsonl" else "validation"
        selected = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        selected = [r for r in selected if r["task"] == "fibrosis"]
        if len(selected) != (65 if split == "train" else 29):
            raise ValueError("Expected the original65/29 fibrosis development patients")
        if any(r.get("split") != split for r in selected):
            raise ValueError("Wrong source partition")
        records.extend(selected)
    ids = [r["patient_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate or overlapping source patients")
    safe = [safe_record({**record, "features_path": None}) for record in records]
    model_dir = ROOT / "models/pretrained/qwen3_1_7b"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    model = (
        AutoModel.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(args.device)
        .requires_grad_(False)
        .eval()
    )
    if any("lora" in name.lower() for name, _ in model.named_parameters()):
        raise ValueError("Only the original pretrained base is permitted")
    before = state_digest(model)
    args.output.mkdir(parents=True)
    outputs = []
    started = time.monotonic()
    for start in range(0, len(records), 8):
        batch_records = safe[start : start + 8]
        real_count = len(batch_records)
        batch_records += [batch_records[-1]] * (8 - real_count)
        input_ids = torch.full((8, 256), pad, dtype=torch.long, device=args.device)
        mask = torch.zeros_like(input_ids)
        for i, row in enumerate(batch_records):
            tokens = tokenizer(
                row["prompt"], add_special_tokens=True, truncation=False
            )["input_ids"]
            if not 0 < len(tokens) < 256:
                raise ValueError("Baseline prompt lies outside the fixed text budget")
            input_ids[i, : len(tokens)] = torch.tensor(tokens, device=args.device)
            mask[i, : len(tokens)] = 1
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
        with torch.no_grad():
            hidden = model(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
            ).last_hidden_state.float()
            mean = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            last = hidden[torch.arange(8, device=args.device), mask.sum(1) - 1]
            vectors = torch.cat([mean, last], -1).cpu().numpy()
        for i in range(real_count):
            original = records[start + i]
            array = vectors[i]
            if array.shape != (4096,) or not np.isfinite(array).all():
                raise ValueError("Invalid original-Qwen feature vector")
            path = args.output / f"{original['patient_id']}.npy"
            np.save(path, array, allow_pickle=False)
            outputs.append(
                {
                    "patient_id": original["patient_id"],
                    "split": original["split"],
                    "features_path": str(path.relative_to(ROOT)),
                    "features_sha256": sha(path),
                    "feature_shape": [4096],
                    "all_finite": True,
                }
            )
    after = state_digest(model)
    if before != after or any(p.grad is not None for p in model.parameters()):
        raise AssertionError("Frozen foundation text encoder changed")
    manifest = {
        "status": "passed_frozen_foundation_extraction",
        "model": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "modality": "baseline_clinical_text",
        "features_dim": 4096,
        "pooling": "visible-token mean followed by final visible token",
        "encoding_layout": "batch8_text256_right_padding_final_duplicates_discarded",
        "base_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": 0,
        "supervised_OSIC_adapters_or_heads_loaded": False,
        "clinical_outcomes_used_as_features": False,
        "reports_or_patient_ids_in_prompt": False,
        "parameter_and_buffer_digest_before": before,
        "parameter_and_buffer_digest_after": after,
        "extraction_seconds": time.monotonic() - started,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(args.device),
        "gpu": torch.cuda.get_device_name(args.device),
        "source_manifests": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "source_model_files": {
            str(p.relative_to(ROOT)): sha(p) for p in model_dir.glob("*.safetensors")
        },
        "script_sha256": sha(__file__),
        "baseline_intake_sha256": sha(ROOT / "src/lungct/flexible_trajectory_v2.py"),
        "records": outputs,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "records": len(outputs),
                "seconds": manifest["extraction_seconds"],
            }
        )
    )


if __name__ == "__main__":
    main()
