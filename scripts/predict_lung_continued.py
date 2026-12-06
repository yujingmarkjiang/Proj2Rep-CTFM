#!/usr/bin/env python3
"""CUDA inference for exploratory continued models, without inherited intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from predict_shared_lung import safe_input
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import (
    load_fusion_model,
    numeric_vector,
    predict_fusion_records,
)
from lungct.shared_llm import load_shared_model, predict_records


def predict(record, checkpoint, device="cuda:0", weeks=None):
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for the continued language model")
    checkpoint = Path(checkpoint).resolve()
    config = json.loads((checkpoint / "model_config.json").read_text())
    row, flags = safe_input(record)
    fusion = config.get("model_type") == "clinical_fusion_v1"
    model = (
        load_fusion_model(checkpoint, device)
        if fusion
        else load_shared_model(checkpoint, device)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], local_files_only=True
    )
    infer = predict_fusion_records if fusion else predict_records
    prediction = infer(model, tokenizer, [row], device=device, root=ROOT)[0]
    if fusion:
        numeric = numeric_vector(row, model.numeric_state)
        if np.abs(numeric[:15]).max() > 4:
            flags.append(
                "At least one numeric input exceeds four training standard deviations"
            )
    identity = {}
    for path in checkpoint.rglob("*"):
        if path.is_file():
            identity[str(path.relative_to(checkpoint))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    result = {
        "patient_id": row["patient_id"],
        "task": row["task"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": identity,
        "model_type": config.get("model_type", "shared_lung"),
        "exploratory_continuation": True,
        "research_only": True,
        "support_flags": flags,
        "prediction": prediction,
        "uncertainty_status": "No calibration attached to these continued weights; old-model bands are not reused",
        "validation_scope": "Model selection uses previously explored development data; no new independent test claim",
    }
    if row["task"] == "fibrosis":
        forecasts = []
        for week in weeks or [row["landmark_week"] + 26, row["landmark_week"] + 52]:
            if not np.isfinite(week) or week <= row["landmark_week"]:
                raise ValueError("Forecast weeks must follow the clinical assessment")
            value = (
                row["baseline_fvc_ml"]
                + (week - row["baseline_week"])
                / 52
                * 1000
                * prediction["fibrosis_slope_1000ml"]
            )
            unsupported = value <= 0 or week > row["landmark_week"] + 52
            forecasts.append(
                {
                    "week": week,
                    "mean_fvc_ml": value,
                    "abstain_from_interpretation": unsupported,
                }
            )
            if unsupported:
                flags.append(
                    "Unsupported extrapolation or nonpositive physiological prediction"
                )
        result["forecasts"] = forecasts
        result["endpoint"] = (
            "Future FVC trajectory; not PPF diagnosis or treatment selection"
        )
    else:
        result["predicted_class_at_exploratory_threshold_0_5"] = int(
            prediction["copd_probability"] >= 0.5
        )
        result["abstain_from_interpretation"] = bool(flags)
        result["endpoint"] = (
            "Post-BD FEV1/FVC<0.70 in the BD-selected cohort; not population screening or CT-based COPD diagnosis"
        )
    result["support_flags"] = sorted(set(flags))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weeks", type=float, nargs="+")
    args = parser.parse_args()
    if args.checkpoint is None:
        selection = json.loads(
            (ROOT / "results/shared_lung_continued/selection.json").read_text()
        )
        args.checkpoint = ROOT / selection["selected_checkpoint"]
    if args.output.exists():
        raise FileExistsError("Choose a new inference output path")
    result = predict(
        json.loads(args.record_json.read_text()),
        args.checkpoint,
        args.device,
        args.weeks,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "task": result["task"]}))


if __name__ == "__main__":
    main()
