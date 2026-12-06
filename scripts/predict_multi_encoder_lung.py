#!/usr/bin/env python3
"""Shared frozen Qwen decisions with separately audited CT encoder adapters."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from predict_flexible_trajectory import curve_forecasts, encode_single_record
from predict_lung_expanded import allowed_expanded_input
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import load_fusion_model
from lungct.flexible_trajectory import checkpoint_identity
from lungct.flexible_trajectory_v3 import (
    INPUT_PROTOCOL,
    safe_record,
)
from lungct.multi_encoder_fusion import BANK_ORDER, MultiEncoderFusionPredictor


def load_image_features(path, patient_id, expected_revisions=None):
    """Require an explicit patient join and byte identity for each external array."""
    if path is None:
        return {}, {}
    path = Path(path)
    payload = json.loads(path.read_text())
    if str(payload["patient_id"]) != str(patient_id):
        raise ValueError("Image features belong to a different patient")
    specs = payload["encoders"]
    if not isinstance(specs, dict) or not set(specs).issubset(BANK_ORDER):
        raise ValueError("Unknown image encoder")
    features, receipts = {}, {}
    for name, spec in specs.items():
        if spec is None:
            continue
        if expected_revisions is not None and (
            name not in expected_revisions
            or spec.get("encoder_revision") != expected_revisions[name]
        ):
            raise ValueError(f"Image encoder revision mismatch: {name}")
        source = Path(spec["path"])
        if not source.is_absolute():
            source = path.parent / source
        with source.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != spec["sha256"]:
            raise ValueError(f"Image feature checksum mismatch: {name}")
        array = np.asarray(np.load(source, allow_pickle=False), dtype=np.float32)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError(
                "Each image bank must supply a finite one-dimensional vector"
            )
        features[name] = array[None]
        receipts[name] = {
            "path": str(source.resolve()),
            "sha256": actual,
            "encoder_revision": spec.get("encoder_revision"),
        }
    return features, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image-features", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weeks", nargs="+", type=float)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for the shared pretrained model")
    if args.output.exists():
        raise FileExistsError("Choose a fresh inference output path")
    predictor = MultiEncoderFusionPredictor.load(args.checkpoint, args.device)
    cfg = predictor.config
    if cfg.get("input_protocol") != INPUT_PROTOCOL:
        raise ValueError(
            "Fusion checkpoint requires a different clinical input protocol"
        )
    source = Path(cfg["parent_checkpoint"])
    if checkpoint_identity(source) != cfg["parent_checkpoint_sha256"]:
        raise ValueError("Frozen shared parent checkpoint changed")
    protocol_source = ROOT / "src/lungct/flexible_trajectory_v3.py"
    if (
        hashlib.sha256(protocol_source.read_bytes()).hexdigest()
        != cfg["input_protocol_source_sha256"]
    ):
        raise ValueError("Clinical input protocol implementation changed")
    intake_source = ROOT / "src/lungct/flexible_trajectory_v2.py"
    if (
        hashlib.sha256(intake_source.read_bytes()).hexdigest()
        != cfg["input_intake_source_sha256"]
    ):
        raise ValueError("Validated baseline intake implementation changed")
    raw = json.loads(args.record_json.read_text())
    record = safe_record(raw)
    _, flags = allowed_expanded_input(raw)
    common = dict(record)
    common["features_path"] = None
    common.pop("features_sha256", None)
    parent = load_fusion_model(source, device=args.device).requires_grad_(False).eval()
    parent_config = json.loads((source / "model_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        parent_config["base_model"], local_files_only=True
    )
    encoded = encode_single_record(
        SimpleNamespace(parent=parent),
        tokenizer,
        common,
        args.device,
    )
    if encoded["ct_present_used"]:
        raise AssertionError("The common Qwen clinical route must have CT absent")
    result = {
        "patient_id": record["patient_id"],
        "task": record["task"],
        "checkpoint": str(args.checkpoint.resolve()),
        "research_only": True,
        "input_protocol": INPUT_PROTOCOL,
        "inference_encoding_layout": "fixed_batch8_text256_bf16",
        "common_qwen_ct_present": False,
        "support_flags": flags,
        "uncertainty_status": "No matched calibration for multi-encoder weights",
    }
    if record["task"] == "fibrosis":
        banks, receipts = load_image_features(
            args.image_features, record["patient_id"], cfg["encoder_revisions"]
        )
        coefficients, available = predictor.coefficients(
            [record], banks, encoded["features"][None]
        )
        result.update(
            active_encoder_branches=cfg["active_banks"],
            image_encoders_used={
                bank: bool(available[0, i]) for i, bank in enumerate(BANK_ORDER)
            },
            image_feature_receipts=receipts,
            frozen_parent_linear_change_ml_per_year=1000 * encoded["base_slope"],
            nodal_residuals_ml=(1000 * coefficients[0]).tolist(),
            forecasts=curve_forecasts(
                record,
                encoded["base_slope"],
                coefficients[0],
                args.weeks,
                tuple(cfg["knots"]),
            ),
        )
        missing = [
            bank
            for bank in cfg["active_banks"]
            if not available[0, BANK_ORDER.index(bank)]
        ]
        if missing:
            result["support_flags"].append(
                "Unavailable image branches: " + ", ".join(missing)
            )
        result["support_flags"].append(
            "Repeated development validation; external prognostic benefit unestablished"
        )
    else:
        probability = float(torch.sigmoid(torch.tensor(encoded["copd_logit"])))
        result.update(
            post_bd_obstruction_probability=probability,
            copd_logit=encoded["copd_logit"],
            image_encoders_used={},
            endpoint="Recorded post-BD FEV1/FVC<0.70; not a CT-based COPD diagnosis",
        )
        result["support_flags"].append(
            "Image fusion was trained for fibrosis; COPD uses the unchanged shared clinical head"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "task": record["task"]}))


if __name__ == "__main__":
    main()
