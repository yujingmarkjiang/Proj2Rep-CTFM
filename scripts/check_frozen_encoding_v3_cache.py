#!/usr/bin/env python3
"""Verify V3 fixed-layout single-record inference against every common cache row."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import load_fusion_model
from lungct.flexible_trajectory import checkpoint_identity
from lungct.flexible_trajectory_v3 import INPUT_PROTOCOL, encode_curve_records


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def differences(encoded, cached, index):
    difference = encoded["features"].astype(float) - cached["features"][index]
    slope_diff = encoded["base_slope"] - float(cached["base_slope"][index])
    logit_diff = encoded["copd_logit"] - float(cached["copd_logit"][index])
    return {
        "feature_max_absolute_difference": float(np.max(np.abs(difference))),
        "feature_rmse": float(np.sqrt(np.mean(difference**2))),
        "feature_squared_error_sum": float(np.sum(difference**2)),
        "base_slope_liters_per_year": encoded["base_slope"],
        "cached_base_slope_liters_per_year": float(cached["base_slope"][index]),
        "base_slope_difference_liters_per_year": slope_diff,
        "copd_logit_difference": logit_diff,
        "features_exact": bool(
            np.array_equal(encoded["features"], cached["features"][index])
        ),
        "base_slope_exact": slope_diff == 0,
        "copd_logit_exact": logit_diff == 0,
        "ct_present_used": encoded["ct_present_used"],
    }


def summarize(rows):
    return {
        "records": len(rows),
        "feature_exact_count": sum(row["features_exact"] for row in rows),
        "base_slope_exact_count": sum(row["base_slope_exact"] for row in rows),
        "copd_logit_exact_count": sum(row["copd_logit_exact"] for row in rows),
        "feature_max_absolute_difference": max(
            row["feature_max_absolute_difference"] for row in rows
        ),
        "feature_rmse_all_elements": float(
            np.sqrt(
                sum(row["feature_squared_error_sum"] for row in rows)
                / (2080 * len(rows))
            )
        ),
        "base_slope_max_absolute_difference_liters_per_year": max(
            abs(row["base_slope_difference_liters_per_year"]) for row in rows
        ),
        "base_slope_rmse_liters_per_year": float(
            np.sqrt(
                np.mean(
                    [row["base_slope_difference_liters_per_year"] ** 2 for row in rows]
                )
            )
        ),
        "inexact_feature_patient_ids": [
            row["patient_id"] for row in rows if not row["features_exact"]
        ],
        "inexact_base_slope_patient_ids": [
            row["patient_id"] for row in rows if not row["base_slope_exact"]
        ],
    }


def main():
    torch.set_num_threads(8)
    device = "cuda:6"
    source = ROOT / "checkpoints/lung_expanded_fit/best_training"
    source_before = checkpoint_identity(source)
    paths = [
        ROOT / f"results/multi_encoder_common_v3/frozen_{split}_cache.npz"
        for split in ["training", "validation"]
    ]
    cache_sha_before = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    records = {
        split: [
            json.loads(line)
            for line in (
                ROOT / f"data/processed/shared_lung_expanded_tcga/{filename}.jsonl"
            )
            .read_text()
            .splitlines()
            if line.strip()
        ]
        for split, filename in [("training", "train"), ("validation", "validation")]
    }
    parent = load_fusion_model(source, device=device).eval()
    parent.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "models/pretrained/qwen3_1_7b", local_files_only=True
    )
    wrapper = SimpleNamespace(parent=parent)
    started = time.monotonic()
    result = {
        "input_protocol": INPUT_PROTOCOL,
        "device": device,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": source_before,
        "splits": {},
        "demos": [],
    }
    for split, path in zip(["training", "validation"], paths, strict=True):
        cache = dict(np.load(path, allow_pickle=False))
        by_id = {record["patient_id"]: record for record in records[split]}
        rows = []
        for index, patient_id in enumerate(cache["patient_ids"]):
            record = copy.deepcopy(by_id[str(patient_id)])
            record["features_path"] = None
            record.pop("features_sha256", None)
            encoded = encode_curve_records(
                wrapper, tokenizer, [record] * 8, batch_size=8, device=device, root=ROOT
            )[0]
            rank = index % 8
            rank_count = len(range(rank, len(cache["patient_ids"]), 8))
            original_batch_size = min(8, rank_count - (index // 8 // 8) * 8)
            rows.append(
                {
                    "patient_id": str(patient_id),
                    "original_rank": rank,
                    "original_unpadded_record_count": original_batch_size,
                    "actual_parent_forward_batch_size": 8,
                    "actual_input_text_positions": 256,
                    **differences(encoded, cache, index),
                }
            )
        result["splits"][split] = {"summary": summarize(rows), "per_patient": rows}
        print(
            json.dumps({"split": split, **result["splits"][split]["summary"]}),
            flush=True,
        )
    demos = []
    for split, source_name in [
        ("training", "GEO_GSE132607"),
        ("training", "CDC_NHANES"),
        ("training", "TCGA_PFT"),
        ("validation", "CDC_NHANES"),
    ]:
        index, record = next(
            (i, row)
            for i, row in enumerate(records[split])
            if row.get("source") == source_name
        )
        cache = dict(
            np.load(
                ROOT / f"results/flexible_trajectory_v3/frozen_{split}_cache.npz",
                allow_pickle=False,
            )
        )
        single = encode_curve_records(
            wrapper, tokenizer, [record], batch_size=8, device=device, root=ROOT
        )[0]
        eight = encode_curve_records(
            wrapper, tokenizer, [record] * 8, batch_size=8, device=device, root=ROOT
        )[0]
        demos.append(
            {
                "split": split,
                "source": source_name,
                "patient_id": record["patient_id"],
                "single_against_archive": differences(single, cache, index),
                "replicated_eight_against_archive": differences(eight, cache, index),
            }
        )
    result["demos"] = demos
    result["elapsed_seconds_after_parent_load"] = time.monotonic() - started
    result["source_checkpoint_unchanged"] = checkpoint_identity(source) == source_before
    result["common_cache_files_unchanged"] = all(
        sha(ROOT / path) == expected for path, expected in cache_sha_before.items()
    )
    result["only_existing_training_validation_read"] = True
    result["cache_files_sha256"] = cache_sha_before
    out = ROOT / "results/model_upgrade_20261115/fixed_layout_v3_cache_parity.json"
    if out.exists():
        raise FileExistsError("Preserve prior V3 cache audit")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "result": str(out),
                "seconds": result["elapsed_seconds_after_parent_load"],
                "demos": demos,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
