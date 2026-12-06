#!/usr/bin/env python3
"""GPU inference for a frozen shared model with a baseline-anchored FVC curve."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.flexible_trajectory import forecast_fvc


def encode_single_record(model, tokenizer, record, device):
    """Use the fitted fixed batch/text shape without other patients' inputs."""
    from lungct.flexible_trajectory_v3 import encode_curve_records, safe_record

    checked = safe_record(record)
    token_ids = tokenizer(checked["prompt"], add_special_tokens=True, truncation=False)[
        "input_ids"
    ]
    if len(token_ids) >= 256:
        raise ValueError(
            "Baseline prompt exceeds the supported fixed-layout token budget"
        )

    return encode_curve_records(
        model,
        tokenizer,
        [checked],
        batch_size=8,
        max_tokens=256,
        device=device,
        root=ROOT,
    )[0]


def curve_forecasts(
    record, slope, coefficients, weeks=None, knots=(0.25, 0.5, 0.75, 1.0)
):
    """Keep assessment and original baseline clocks separate at requested times."""
    baseline_week = float(record["baseline_week"])
    assessment_week = float(record["landmark_week"])
    baseline_fvc = float(record["baseline_fvc_ml"])
    if (
        not np.isfinite([baseline_week, assessment_week, baseline_fvc]).all()
        or baseline_fvc <= 0
        or assessment_week < max(0, baseline_week)
    ):
        raise ValueError(
            "Need valid baseline FVC and assessment at/after baseline and CT"
        )
    requested = np.asarray(
        [assessment_week + 26, assessment_week + 52] if weeks is None else weeks,
        dtype=np.float64,
    )
    if (
        requested.ndim != 1
        or not requested.size
        or not np.isfinite(requested).all()
        or (requested <= assessment_week).any()
    ):
        raise ValueError(
            "Forecast weeks must be finite and follow the clinical assessment"
        )
    times = (requested - baseline_week) / 52
    predicted = forecast_fvc(
        baseline_fvc,
        slope,
        torch.as_tensor(coefficients, dtype=torch.float64),
        torch.from_numpy(times),
        knots,
    ).numpy()
    return [
        {
            "week": float(week),
            "weeks_after_assessment": float(week - assessment_week),
            "years_after_baseline": float(elapsed),
            "mean_fvc_ml": float(value),
            "terminal_residual_held_constant": bool(elapsed > knots[-1]),
            "outside_52_week_assessment_horizon": bool(week > assessment_week + 52),
            "nonpositive_prediction": bool(value <= 0),
            "abstain_from_interpretation": bool(
                value <= 0 or week > assessment_week + 52
            ),
        }
        for week, elapsed, value in zip(requested, times, predicted, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/flexible_trajectory_v3/best_training",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weeks", nargs="+", type=float)
    args = parser.parse_args()
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for this research model")
    if args.output.exists():
        raise FileExistsError("Choose a fresh inference output path")

    from predict_lung_expanded import allowed_expanded_input
    from transformers import AutoTokenizer

    from lungct.flexible_trajectory_v3 import (
        load_flexible_model,
        safe_record,
    )

    raw = json.loads(args.record_json.read_text())
    record = safe_record(raw)
    _, input_flags = allowed_expanded_input(raw)
    model = load_flexible_model(args.checkpoint, device=args.device)
    config = json.loads((args.checkpoint / "model_config.json").read_text())
    parent_config = json.loads(
        (Path(config["parent_checkpoint"]) / "model_config.json").read_text()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        parent_config["base_model"], local_files_only=True
    )
    encoded = encode_single_record(model, tokenizer, record, args.device)
    with torch.no_grad():
        coefficients = (
            model(torch.from_numpy(encoded["features"][None]).to(args.device))[0]
            .float()
            .cpu()
            .tolist()
        )
    result = {
        "patient_id": record["patient_id"],
        "task": record["task"],
        "checkpoint": str(args.checkpoint.resolve()),
        "model_config_sha256": hashlib.sha256(
            (args.checkpoint / "model_config.json").read_bytes()
        ).hexdigest(),
        "research_only": True,
        "checkpoint_directory_label": args.checkpoint.name,
        "ct_used": encoded["ct_present_used"],
        "input_protocol": config["input_protocol"],
        "inference_encoding_layout": "fixed_batch8_text256_bf16",
        "support_flags": input_flags,
        "uncertainty_status": "No matched calibration for curve weights; no inherited intervals",
    }
    if record["task"] == "fibrosis":
        result.update(
            frozen_parent_linear_change_ml_per_year=encoded["base_slope"] * 1000,
            curve_knots_years=list(model.knots),
            nodal_residuals_ml=[value * 1000 for value in coefficients],
            forecasts=curve_forecasts(
                record, encoded["base_slope"], coefficients, args.weeks, model.knots
            ),
            support_flags=input_flags
            + [
                "Curve residual is constant after its final knot; the parent slope continues",
                "Experimental curve head; generalization is unestablished",
            ],
        )
    else:
        probability = float(torch.sigmoid(torch.tensor(encoded["copd_logit"])))
        result.update(
            post_bd_obstruction_probability=probability,
            copd_logit=encoded["copd_logit"],
            copd_head_and_pretrained_weights_unchanged_by_curve_training=True,
            endpoint="Recorded post-BD FEV1/FVC<0.70; not a CT-based COPD diagnosis",
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "task": record["task"]}))


if __name__ == "__main__":
    main()
