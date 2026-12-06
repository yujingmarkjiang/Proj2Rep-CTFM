#!/usr/bin/env python3
"""Verify raw baseline records through fixed-layout Qwen and the trained CT head."""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))

from train_multi_encoder_fusion_v2 import load_inputs

from lungct.clinical_fusion import load_fusion_model
from lungct.flexible_trajectory_v3 import encode_curve_records
from lungct.multi_encoder_fusion import MultiEncoderFusionPredictor


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/multi_encoder_fusion_v2.json"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    records, cached, banks, safety = load_inputs(cfg)
    receipt = safety["common_cache_receipt"]
    parent_path = Path(receipt["parent_checkpoint"])
    for relative, expected in receipt["parent_checkpoint_sha256"].items():
        if sha256(parent_path / relative) != expected:
            raise ValueError("Parent source checkpoint changed")
    parent = (
        load_fusion_model(parent_path, device=args.device).requires_grad_(False).eval()
    )
    parent_config = json.loads((parent_path / "model_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        parent_config["base_model"], local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    wrapper = SimpleNamespace(parent=parent)
    predictor_path = ROOT / cfg["checkpoint_dir"] / "nv_glint/seed_17/fixed_final"
    predictor = MultiEncoderFusionPredictor.load(predictor_path, args.device)
    result = {
        "status": "passed",
        "scope": "Raw baseline records through fixed-layout CT-absent Qwen and loaded NV+GLINT GPU adapter",
        "raw_record_to_forecast": True,
        "input_protocol": receipt["input_protocol"],
        "input_protocol_source_sha256": receipt["input_protocol_source_sha256"],
        "input_intake_source_sha256": receipt["input_intake_source_sha256"],
        "device": args.device,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)),
        "checkpoint": str(predictor_path.relative_to(ROOT)),
        "encoding_batch_size": 8,
        "encoding_text_length": 256,
        "splits": {},
    }
    output = ROOT / cfg["result_dir"]
    saved_predictions = json.loads(
        (output / "nv_glint/seed_17/results.json").read_text()
    )
    for split, rows in records.items():
        raw = []
        for record in rows:
            record = {**record, "features_path": None, "ct_present": False}
            record.pop("features_sha256", None)
            raw.append(record)
        encoded = encode_curve_records(
            wrapper, tokenizer, raw, device=args.device, root=ROOT
        )
        features = np.asarray([row["features"] for row in encoded], dtype=np.float32)
        slopes = np.asarray([row["base_slope"] for row in encoded], dtype=np.float32)
        if not np.array_equal(features, cached[split]["features"]):
            raise ValueError(
                f"Raw Qwen features differ from canonical {split} cache: {np.max(np.abs(features - cached[split]['features']))}"
            )
        if not np.array_equal(slopes, cached[split]["base_slope"]):
            raise ValueError("Raw Qwen slopes differ from the canonical cache")
        if any(row["ct_present_used"] for row in encoded):
            raise ValueError("Common Qwen pathway used CT")
        singleton = encode_curve_records(
            wrapper, tokenizer, raw[:1], device=args.device, root=ROOT
        )[0]
        if not np.array_equal(singleton["features"], features[0]) or singleton[
            "base_slope"
        ] != float(slopes[0]):
            raise ValueError("Single-intake and multi-intake Qwen outputs differ")
        times = np.zeros(
            (len(rows), max(len(row["targets"]) for row in rows)), dtype=np.float64
        )
        for i, record in enumerate(rows):
            for j, target in enumerate(record["targets"]):
                times[i, j] = (target["week"] - record["baseline_week"]) / 52
        forecast = predictor.predict(raw, banks[split], features, slopes, times)
        actual = np.concatenate(
            [forecast["fvc_ml"][i, : len(row["targets"])] for i, row in enumerate(rows)]
        )
        references = saved_predictions["selections"]["fixed_final"]["splits"][split][
            "visit_predictions"
        ]
        expected = np.asarray([row["predicted_fvc_ml"] for row in references])
        difference = float(np.max(np.abs(actual - expected)))
        if difference > 0.002:
            raise ValueError(
                f"Raw-record forecast differs from saved GPU training output: {difference}mL"
            )
        missing = predictor.predict(raw, {}, features, slopes, times)
        no_nv = predictor.predict(
            raw,
            {key: value for key, value in banks[split].items() if key != "nv_reason"},
            features,
            slopes,
            times,
        )
        no_glint = predictor.predict(
            raw,
            {key: value for key, value in banks[split].items() if key != "glint"},
            features,
            slopes,
            times,
        )
        result["splits"][split] = {
            "patients": len(rows),
            "raw_Qwen_features_bit_exact": True,
            "raw_Qwen_slopes_bit_exact": True,
            "single_vs_multi_intake_Qwen_bit_exact": True,
            "CT_absent_for_common_Qwen": True,
            "forecast_max_abs_diff_ml_vs_saved_training_predictions": difference,
            "NV_removal_changes_predictions": bool(
                np.max(np.abs(forecast["fvc_ml"] - no_nv["fvc_ml"])) > 0
            ),
            "GLINT_removal_changes_predictions": bool(
                np.max(np.abs(forecast["fvc_ml"] - no_glint["fvc_ml"])) > 0
            ),
            "all_missing_finite": bool(np.isfinite(missing["fvc_ml"]).all()),
            "all_missing_fallback_flags": bool(missing["clinical_only_fallback"].all()),
        }
    (output / "runtime_parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
