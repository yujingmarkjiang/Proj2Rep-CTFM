#!/usr/bin/env python3
"""GPU inference with target-free inputs and explicit task-specific decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from prepare_shared_lung import copd_prompt, fibrosis_prompt
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.shared_evaluation import decline_assessment
from lungct.shared_llm import load_shared_model, predict_records


def checkpoint_identity(checkpoint):
    identity = {}
    for path in sorted(Path(checkpoint).rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                identity[str(path.resolve().relative_to(ROOT))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return identity


def matching_artifact(path, identity):
    if not path.exists():
        return None
    artifact = json.loads(path.read_text())
    return artifact if artifact.get("checkpoint_hashes") == identity else None


def safe_input(record):
    """Rebuild prompts from an explicit allowlist, discarding supplied text/targets."""
    task = record["task"]
    row = {
        "patient_id": str(record.get("patient_id", "local_research_case")),
        "task": task,
    }
    flags = []
    if task == "fibrosis":
        for key in [
            "baseline_age",
            "baseline_fvc_ml",
            "baseline_percent",
            "baseline_week",
            "landmark_week",
        ]:
            row[key] = float(record[key])
            if not np.isfinite(row[key]):
                raise ValueError(f"Nonfinite input: {key}")
        if (
            min(row["baseline_age"], row["baseline_fvc_ml"], row["baseline_percent"])
            <= 0
        ):
            raise ValueError("Age, FVC and predicted percent must be positive")
        if row["landmark_week"] < max(0, row["baseline_week"]):
            raise ValueError("Assessment cannot precede CT or baseline PFT")
        for key in ["baseline_sex", "baseline_smoking_status"]:
            row[key] = str(record[key])
        if row["baseline_sex"] not in ["Male", "Female"] or row[
            "baseline_smoking_status"
        ] not in ["Ex-smoker", "Currently smokes", "Never smoked"]:
            raise ValueError("Unsupported baseline category")
        row["features_path"] = record.get("features_path")
        row["features_sha256"] = record.get("features_sha256")
        if not row["features_path"]:
            flags.append("CT unavailable: missing-modality path used")
        if row["landmark_week"] > 0:
            flags.append(
                "CT predates assessment: interpretation uses scan-to-PFT timing"
            )
        row["prompt"] = fibrosis_prompt(row)
    elif task == "copd":
        fields = [
            "age_years",
            "female",
            "smoking_status",
            "pre_fev1_ml",
            "pre_fvc_ml",
            "pre_fev1_fvc",
            "pre_pef_ml_s",
            "pre_fef257_ml_s",
            "height_cm",
            "bmi",
        ]
        row["features"] = {key: record["features"].get(key) for key in fields}
        f = row["features"]
        for key in fields:
            if key != "smoking_status" and f[key] is not None:
                f[key] = float(f[key])
                if not np.isfinite(f[key]):
                    raise ValueError(f"Nonfinite pre-test input: {key}")
        for key in ["pre_fev1_ml", "pre_fvc_ml"]:
            if f[key] is None or f[key] <= 0:
                raise ValueError(
                    "Positive pre-bronchodilator measurements in mL required"
                )
        if f["pre_fev1_ml"] > f["pre_fvc_ml"]:
            raise ValueError("FEV1 cannot exceed FVC in supported spirometry inputs")
        if f["female"] not in (0, 1):
            raise ValueError("Female indicator must be zero or one")
        if f["smoking_status"] not in ("never", "former", "current", "unknown", None):
            raise ValueError("Unsupported smoking category")
        for key in ["pre_pef_ml_s", "pre_fef257_ml_s", "height_cm", "bmi"]:
            if f[key] is not None and f[key] <= 0:
                raise ValueError(f"Positive value or missing required: {key}")
        ratio = f["pre_fev1_ml"] / f["pre_fvc_ml"]
        if f["pre_fev1_fvc"] is not None and abs(ratio - f["pre_fev1_fvc"]) > 0.001:
            raise ValueError("Pre-test FEV1/FVC disagrees with supplied volumes")
        f["pre_fev1_fvc"] = ratio
        if f["age_years"] is None or not 40 <= f["age_years"] <= 79:
            flags.append("Age outside validated 40–79-year source cohort")
        if not record.get(
            "bronchodilator_selected", record.get("quality", {}).get("selected_bd") == 1
        ):
            flags.append(
                "Bronchodilator-selected target-population eligibility unconfirmed"
            )
        if record.get("features_path"):
            flags.append("COPD CT input unsupported by current supervision")
        row["features_path"] = None
        row["prompt"] = copd_prompt(row)
    else:
        raise ValueError("Task must be fibrosis or copd")
    return row, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--calibration",
        type=Path,
        default=ROOT / "results/shared_lung_v1/calibration.json",
    )
    parser.add_argument("--weeks", type=float, nargs="+")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.checkpoint is None:
        selection = json.loads(
            (ROOT / "results/shared_lung_v1/model_selection.json").read_text()
        )
        args.checkpoint = ROOT / selection["selected_checkpoint"]
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("Use CUDA for neural inference")
    row, flags = safe_input(json.loads(args.record_json.read_text()))
    model = load_shared_model(args.checkpoint, device=args.device)
    cfg = json.loads((args.checkpoint / "model_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], local_files_only=True)
    prediction = predict_records(
        model, tokenizer, [row], device=args.device, root=ROOT
    )[0]
    output = {
        "patient_id": row["patient_id"],
        "task": row["task"],
        "model": "shared pretrained Qwen with fine-tuned task modules and frozen NV-Reason CT features",
        "research_only": True,
        "support_flags": flags,
        "ct_used": prediction["ct_present_used"],
        "clinical_prior_mode": prediction["clinical_prior_mode"],
    }
    if row["task"] == "fibrosis":
        weeks = args.weeks or [row["landmark_week"] + 26, row["landmark_week"] + 52]
        mode = "ct_available" if prediction["ct_present_used"] else "ct_missing"
        radius = None
        identity = checkpoint_identity(args.checkpoint)
        cal = matching_artifact(args.calibration, identity)
        if cal is not None:
            radius = cal["modes"][mode]["shared_llm"]["radius_ml"]
        else:
            flags.append(
                "No calibration artifact matching this checkpoint; intervals omitted"
            )
        train_metrics = ROOT / "results/shared_lung_v1/development_evaluation.json"
        sd = None
        dev = matching_artifact(train_metrics, identity)
        if dev is not None:
            sd = dev["train"][f"fibrosis_{mode}"]["shared_llm"]["metrics"][
                "patient_weighted_rmse_ml"
            ]
        forecasts = []
        for week in weeks:
            if not np.isfinite(week) or week <= row["landmark_week"]:
                raise ValueError("Forecast weeks must follow the clinical assessment")
            if week > row["landmark_week"] + 52:
                flags.append(
                    "Forecast exceeds studied 52-week horizon; interval unsupported"
                )
                current_radius = None
            else:
                current_radius = radius
            mean = (
                row["baseline_fvc_ml"]
                + (week - row["baseline_week"])
                / 52
                * prediction["fibrosis_slope_1000ml"]
                * 1000
            )
            result = {"week": week, "mean_fvc_ml": mean}
            if mean <= 0:
                flags.append(
                    "Nonpositive extrapolated FVC: numerical forecast invalid; abstain"
                )
                result["abstain_from_interpretation"] = True
                forecasts.append(result)
                continue
            if current_radius is not None:
                result.update(
                    lower_fvc_ml=mean - current_radius,
                    upper_fvc_ml=mean + current_radius,
                )
            if sd is not None:
                result["decline_assessment"] = decline_assessment(
                    row["baseline_fvc_ml"], mean, max(sd, 25), current_radius
                )
            forecasts.append(result)
        output.update(
            annual_fvc_change_ml=prediction["fibrosis_slope_1000ml"] * 1000,
            clinical_prior_annual_change_ml=prediction.get("fibrosis_prior_1000ml", 0)
            * 1000,
            llm_annual_change_correction_ml=prediction["fibrosis_residual_1000ml"]
            * 1000,
            forecasts=forecasts,
            decision_scope="FVC trajectory and relative-decline research assessment; not PPF diagnosis or treatment selection",
        )
    else:
        probability = prediction["copd_probability"]
        output.update(
            post_bronchodilator_obstruction_probability=probability,
            clinical_prior_logit=prediction.get("copd_prior_logit", 0),
            llm_logit_correction=prediction["copd_residual_logit"],
            research_threshold=0.5,
            predicted_class_at_research_threshold=int(probability >= 0.5),
            abstain_from_interpretation=bool(flags),
            decision_scope="Post-BD FEV1/FVC<0.70 in BD-selected adults; requires actual post-BD spirometry for confirmation; not CT-COPD or population screening",
        )
    output["support_flags"] = sorted(set(flags))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "task": row["task"]}))


if __name__ == "__main__":
    main()
