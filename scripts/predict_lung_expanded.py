#!/usr/bin/env python3
"""Target-free CUDA inference for original, COMET and TCGA clinical records."""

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
from lungct.clinical_fusion import collate_fusion_inputs, load_fusion_model
from lungct.expanded_inputs import is_comet, is_tcga, prepare_expanded_record


def allowed_expanded_input(record):
    """Discard free text, raw post-test values, labels and fitted-prior overrides."""
    if is_comet(record):
        allowed = [
            "patient_id",
            "baseline_age",
            "baseline_sex",
            "baseline_fvc_ml",
            "baseline_percent",
            "baseline_ever_smoker",
        ]
        row = {k: record[k] for k in allowed}
        if row["baseline_ever_smoker"] not in (0, 1) or row["baseline_sex"] not in (
            "Male",
            "Female",
        ):
            raise ValueError(
                "COMET requires released sex and binary ever-smoking history"
            )
        for key in ["baseline_age", "baseline_fvc_ml", "baseline_percent"]:
            row[key] = float(row[key])
            if not np.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(
                    "COMET age, FVC and predicted percent must be positive and finite"
                )
        row.update(
            source="GEO_GSE132607",
            cohort="COMET_IPF_US",
            task="fibrosis",
            baseline_week=0.0,
            landmark_week=0.0,
            baseline_smoking_status="Never smoked"
            if row["baseline_ever_smoker"] == 0
            else "Unknown ever-smoker",
            features_path=None,
        )
        return row, ["Clinical-only COMET study baseline; CT date is unavailable"]
    if is_tcga(record):
        source = record["features"]
        names = [
            "age_years",
            "female",
            "smoking_status",
            "pack_years",
            "pre_fev1_fvc",
            "pre_fev1_percent_predicted",
        ]
        features = {k: source.get(k) for k in names}
        for key in names:
            if key != "smoking_status" and features[key] is not None:
                features[key] = float(features[key])
                if not np.isfinite(features[key]) or features[key] < 0:
                    raise ValueError(
                        "TCGA pre-test numeric fields must be finite nonnegative values or missing"
                    )
        if features["female"] not in (0, 1, None) or features["smoking_status"] not in (
            "never",
            "former",
            "current",
            "unknown",
            None,
        ):
            raise ValueError("Unsupported TCGA demographic category")
        for key in [
            "pre_fev1_ml",
            "pre_fvc_ml",
            "pre_pef_ml_s",
            "pre_fef257_ml_s",
            "height_cm",
            "bmi",
        ]:
            features[key] = None
        return {
            "patient_id": str(record.get("patient_id", "local_tcga_case")),
            "task": "copd",
            "source": "TCGA_PFT",
            "cohort": str(record.get("cohort", "TCGA_PFT")),
            "features": features,
            "features_path": None,
        }, [
            "Lung-cancer PFT cohort; not a general-population COPD screen",
            "Absolute spirometry volumes, quality grades and CT are unavailable in this input",
        ]
    return safe_input(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/lung_expanded_fit/best_training",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weeks", type=float, nargs="+")
    args = parser.parse_args()
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU for the expanded model")
    if args.output.exists():
        raise FileExistsError("Choose a fresh inference output path")
    row, flags = allowed_expanded_input(json.loads(args.record_json.read_text()))
    model = load_fusion_model(args.checkpoint, device=args.device)
    config = json.loads((args.checkpoint / "model_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], local_files_only=True
    )
    encoded = prepare_expanded_record(row, tokenizer, root=ROOT, model=model)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    batch = {
        k: v.to(args.device) for k, v in collate_fusion_inputs([encoded], pad).items()
    }
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(**batch)
    result = {
        "patient_id": row["patient_id"],
        "task": row["task"],
        "checkpoint": str(args.checkpoint),
        "model_config_sha256": hashlib.sha256(
            (args.checkpoint / "model_config.json").read_bytes()
        ).hexdigest(),
        "research_only": True,
        "training_fit_selected": args.checkpoint.name == "best_training",
        "ct_used": encoded["ct_present"],
        "support_flags": flags,
        "uncertainty_status": "No matched calibration for these expanded weights; old-model intervals are not reused",
    }
    if row["task"] == "fibrosis":
        slope = float(output["fibrosis_slope_1000ml"][0])
        forecasts = []
        for week in args.weeks or [
            row["landmark_week"] + 26,
            row["landmark_week"] + 52,
        ]:
            if not np.isfinite(week) or week <= row["landmark_week"]:
                raise ValueError("Forecast weeks must follow the clinical assessment")
            value = (
                row["baseline_fvc_ml"]
                + (week - row["baseline_week"]) / 52 * slope * 1000
            )
            forecasts.append(
                {
                    "week": week,
                    "mean_fvc_ml": value,
                    "abstain_from_interpretation": value <= 0
                    or week > row["landmark_week"] + 52,
                }
            )
        result.update(
            annual_fvc_change_ml=slope * 1000,
            forecasts=forecasts,
            numeric_query_correction_ml_per_year=float(
                output["fibrosis_numeric_query_correction"][0]
            )
            * 1000,
        )
    else:
        probability = float(torch.sigmoid(output["copd_logit"][0]))
        result.update(
            post_bd_obstruction_probability=probability,
            exploratory_class_at_0_5=int(probability >= 0.5),
            numeric_query_logit_correction=float(
                output["copd_numeric_query_correction"][0]
            ),
            endpoint="Recorded post-BD FEV1/FVC<0.70; requires clinical confirmation, not CT-based COPD diagnosis",
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "task": row["task"]}))


if __name__ == "__main__":
    main()
