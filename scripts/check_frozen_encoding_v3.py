#!/usr/bin/env python3
"""Actual GPU fixed-layout encoding parity before fitting the V3 curve head."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import load_fusion_model
from lungct.flexible_trajectory_v3 import (
    ENCODING_LAYOUT,
    INPUT_PROTOCOL,
    encode_curve_records,
)


def main():
    torch.set_num_threads(8)
    records = {}
    for split in ["train", "validation"]:
        records[split] = [
            json.loads(line)
            for line in (
                ROOT / f"data/processed/shared_lung_expanded_tcga/{split}.jsonl"
            )
            .read_text()
            .splitlines()
        ]
    selected = []
    for split, source in [
        ("train", None),
        ("train", "GEO_GSE132607"),
        ("train", "CDC_NHANES"),
        ("train", "TCGA_PFT"),
        ("validation", None),
        ("validation", "CDC_NHANES"),
    ]:
        selected.append(
            next(row for row in records[split] if row.get("source") == source)
        )
    selected.extend([records["train"][64], records["validation"][28]])
    selected = copy.deepcopy(selected)
    for row in selected:
        row["features_path"] = None
        row.pop("features_sha256", None)
    parent = load_fusion_model(
        ROOT / "checkpoints/lung_expanded_fit/best_training", device="cuda:6"
    ).eval()
    parent.requires_grad_(False)
    wrapper = SimpleNamespace(parent=parent)
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "models/pretrained/qwen3_1_7b", local_files_only=True
    )
    together = encode_curve_records(
        wrapper, tokenizer, selected, device="cuda:6", root=ROOT
    )
    details = []
    for record, batch in zip(selected, together, strict=True):
        duplicate = encode_curve_records(
            wrapper, tokenizer, [record] * 8, device="cuda:6", root=ROOT
        )[0]
        single = encode_curve_records(
            wrapper, tokenizer, [record], device="cuda:6", root=ROOT
        )[0]
        checks = {
            "patient_id": record["patient_id"],
            "features_mixed_vs_duplicate_exact": bool(
                np.array_equal(batch["features"], duplicate["features"])
            ),
            "features_mixed_vs_single_exact": bool(
                np.array_equal(batch["features"], single["features"])
            ),
            "slope_mixed_vs_duplicate_exact": batch["base_slope"]
            == duplicate["base_slope"],
            "slope_mixed_vs_single_exact": batch["base_slope"] == single["base_slope"],
            "copd_mixed_vs_duplicate_exact": batch["copd_logit"]
            == duplicate["copd_logit"],
            "copd_mixed_vs_single_exact": batch["copd_logit"] == single["copd_logit"],
            "ct_present_used": batch["ct_present_used"],
        }
        assert all(value for key, value in checks.items() if key.endswith("exact")), (
            checks
        )
        assert not batch["ct_present_used"]
        details.append(checks)
    output = ROOT / "results/model_upgrade_20261115/fixed_layout_v3_preflight.json"
    output.write_text(
        json.dumps(
            {
                "status": "passed",
                "input_protocol": INPUT_PROTOCOL,
                "encoding_layout": ENCODING_LAYOUT,
                "input_protocol_source_sha256": hashlib.sha256(
                    (ROOT / "src/lungct/flexible_trajectory_v3.py").read_bytes()
                ).hexdigest(),
                "device": "cuda:6",
                "records": details,
                "actual_pretrained_parent": True,
                "all_feature_slope_copd_outputs_exact_across_mixed_duplicate_and_single_intake": True,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps({"status": "passed", "cases": len(details), "output": str(output)})
    )


if __name__ == "__main__":
    main()
