#!/usr/bin/env python3
"""GPU evaluation and an explicit freeze before held-out shared-model tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.shared_evaluation import (
    bootstrap_patient_difference,
    fibrosis_summary,
    simultaneous_radius,
)
from lungct.shared_llm import load_shared_model, predict_records


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read_rows(split):
    return [
        json.loads(s)
        for s in (ROOT / f"data/processed/shared_lung_v1/{split}.jsonl")
        .read_text()
        .splitlines()
    ]


def task_rows(rows, task):
    return [r for r in rows if r["task"] == task]


def checkpoint_hashes(directory):
    return {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted(Path(directory).resolve().rglob("*"))
        if p.is_file()
    }


def copd_metrics(records, predictions):
    if [r["patient_id"] for r in records] != [r["patient_id"] for r in predictions]:
        raise ValueError("COPD prediction patient order does not match outcomes")
    y = np.asarray([r["label"] for r in records])
    p = np.asarray([r["copd_probability"] for r in predictions])
    if len(y) != len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid COPD probabilities")
    positive = p >= 0.5
    sensitivity = float(positive[y == 1].mean()) if (y == 1).any() else None
    specificity = float((~positive[y == 0]).mean()) if (y == 0).any() else None
    result = {
        "patients": len(y),
        "positive_labels": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, p)) if y.sum() else None,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "threshold": 0.5,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2
        if sensitivity is not None and specificity is not None
        else None,
        "probability_calibration": "not post-hoc calibrated; calibration assessed by held-out Brier/log loss",
    }
    if all("survey" in r for r in records):
        weights = np.asarray([r["survey"]["mec_weight_2yr"] for r in records], float)
        result["mec_weighted_descriptive"] = {
            "auroc": float(roc_auc_score(y, p, sample_weight=weights))
            if len(np.unique(y)) == 2
            else None,
            "brier": float(brier_score_loss(y, p, sample_weight=weights)),
            "log_loss": float(log_loss(y, p, sample_weight=weights, labels=[0, 1])),
            "scope": "descriptive sensitivity analysis within verified subgroup; not population prevalence or design-correct uncertainty",
        }
    return result


def patient_mae(records, slopes):
    return [
        float(
            np.mean(
                [
                    abs(
                        r["baseline_fvc_ml"]
                        + t["elapsed_years"] * s * 1000
                        - t["fvc_ml"]
                    )
                    for t in r["targets"]
                ]
            )
        )
        for r, s in zip(records, slopes, strict=True)
    ]


def fvc_models(records, llm_predictions, radius=None):
    from fit_shared_fvc_baseline import predict_slopes

    if [r["patient_id"] for r in records] != [r["patient_id"] for r in llm_predictions]:
        raise ValueError("Fibrosis prediction patient order does not match outcomes")
    neural = [r["fibrosis_slope_1000ml"] for r in llm_predictions]
    baseline = predict_slopes(
        records, ROOT / "checkpoints/shared_lung_v1/fvc_baseline"
    ).tolist()
    out = {}
    for name, slopes in [
        ("shared_llm", neural),
        ("clinical_ridge", baseline),
        ("baseline_fvc_persistence", [0] * len(records)),
    ]:
        metrics, scores, visits = fibrosis_summary(
            records, slopes, (radius or {}).get(name)
        )
        out[name] = {
            "metrics": metrics,
            "patient_absolute_errors": scores,
            "patient_mae_ml": patient_mae(records, slopes),
            "visits": visits,
            "slopes_1000ml_per_year": slopes,
        }
    out["paired_llm_minus_clinical_mae_ml"] = bootstrap_patient_difference(
        out["shared_llm"]["patient_mae_ml"], out["clinical_ridge"]["patient_mae_ml"]
    )
    return out


def load_on_gpu(checkpoint, device):
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        raise RuntimeError("Neural evaluation is configured to use a GPU")
    model = load_shared_model(checkpoint, device=device)
    config = json.loads((checkpoint / "model_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], local_files_only=True
    )
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["development", "calibrate", "test"], required=True
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints/shared_lung_v1/best"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/shared_lung_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected_result = (
        args.output
        / {
            "development": "development_evaluation.json",
            "calibrate": "joint_lock.json",
            "test": "held_out_evaluation.json",
        }[args.stage]
    )
    if expected_result.exists():
        raise FileExistsError(
            f"Refusing to overwrite scientific evaluation: {expected_result}"
        )
    current_hashes = checkpoint_hashes(args.checkpoint)
    if not current_hashes:
        raise ValueError("Missing checkpoint")
    if args.stage == "test":
        lock = json.loads((args.output / "joint_lock.json").read_text())
        if (
            lock["status"] != "locked_before_test"
            or lock["checkpoint_hashes"] != current_hashes
        ):
            raise ValueError("Checkpoint changed after calibration lock")
        for path, expected in lock["frozen_artifact_hashes"].items():
            if digest(ROOT / path) != expected:
                raise ValueError(f"Frozen artifact changed: {path}")
    model, tokenizer = load_on_gpu(args.checkpoint, args.device)

    def infer(rows, missing=False):
        return predict_records(
            model,
            tokenizer,
            rows,
            batch_size=args.batch_size,
            device=args.device,
            force_missing_ct=missing,
            root=ROOT,
        )

    common = {
        "created_utc": datetime.now(UTC).isoformat(),
        "checkpoint_hashes": current_hashes,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)),
    }
    if args.stage == "development":
        output = {
            **common,
            "selection_scope": "training and validation only; no calibration or held-out outcomes",
        }
        for split in ["train", "validation"]:
            rows = read_rows(split)
            fibrosis, copd = task_rows(rows, "fibrosis"), task_rows(rows, "copd")
            prediction = infer(fibrosis)
            missing_prediction = infer(fibrosis, True)
            cpred = infer(copd)
            output[split] = {
                "fibrosis_ct_available": fvc_models(fibrosis, prediction),
                "fibrosis_ct_missing": fvc_models(fibrosis, missing_prediction),
                "copd_metrics": copd_metrics(copd, cpred),
                "copd_predictions": cpred,
                "fibrosis_predictions": prediction,
                "fibrosis_missing_ct_predictions": missing_prediction,
            }
        save(expected_result, output)
    elif args.stage == "calibrate":
        
        selection_path = args.output / "selection_lock.json"
        if selection_path.exists():
            raise FileExistsError(
                "Selection already locked; use existing calibration artifacts"
            )
        save(
            selection_path, {**common, "status": "checkpoint_frozen_before_calibration"}
        )
        rows = task_rows(read_rows("calibration"), "fibrosis")
        calibration = {
            **common,
            "patient_ids": [r["patient_id"] for r in rows],
            "coverage": 0.90,
            "scope": "24 patients reserved for this model; whole OSIC development source has prior benchmark exposure; QC stress shift has no formal coverage guarantee",
            "modes": {},
        }
        for mode, missing in [("ct_available", False), ("ct_missing", True)]:
            predictions = infer(rows, missing)
            comparisons = fvc_models(rows, predictions)
            calibration["modes"][mode] = {
                name: simultaneous_radius(
                    comparisons[name]["patient_absolute_errors"], 0.90
                )
                for name in ["shared_llm", "clinical_ridge", "baseline_fvc_persistence"]
            }
        calibration_path = args.output / "calibration.json"
        save(calibration_path, calibration)
        copd_selection = ROOT / "results/shared_lung_v1/copd_baselines/selection.json"
        training_dir = (
            ROOT / "results" / args.checkpoint.resolve().parent.name / "training"
        )
        frozen_paths = [
            calibration_path,
            selection_path,
            ROOT / "results/shared_lung_v1/data_protocol.json",
            ROOT / "results/shared_lung_v1/model_selection.json",
            training_dir / "locked_config.json",
            training_dir / "training_receipt.json",
            training_dir / "fitted_loss_scales.json",
            copd_selection,
        ]
        frozen_paths += [
            p
            for p in (ROOT / "checkpoints/shared_lung_v1/fvc_baseline").rglob("*")
            if p.is_file()
        ]
        frozen_paths += [
            p
            for p in (ROOT / "checkpoints/shared_lung_v1/copd_baselines").rglob("*")
            if p.is_file()
        ]
        frozen_paths += [
            ROOT / p
            for p in [
                "scripts/evaluate_shared_lung.py",
                "scripts/predict_shared_lung.py",
                "scripts/fit_shared_fvc_baseline.py",
                "scripts/evaluate_copd_baselines.py",
                "src/lungct/shared_evaluation.py",
                "src/lungct/shared_llm.py",
                "scripts/train_shared_llm.py",
                "scripts/prepare_shared_lung.py",
                "results/encoder_benchmark/features/nv_reason/manifest.json",
                "metadata/model_llm_integrity.json",
            ]
        ]
        
        model_config = json.loads((args.checkpoint / "model_config.json").read_text())
        frozen_paths += [
            p for p in (ROOT / model_config["base_model"]).iterdir() if p.is_file()
        ]
        frozen_paths = sorted({p.resolve() for p in frozen_paths})
        
        frozen_paths += [
            ROOT / f"data/processed/shared_lung_v1/{s}.jsonl"
            for s in ["calibration", "stress_test", "temporal_test"]
        ]
        save(
            expected_result,
            {
                **common,
                "status": "locked_before_test",
                "frozen_artifact_hashes": {
                    str(p.relative_to(ROOT)): digest(p) for p in frozen_paths
                },
                "copd_baseline_selection_sha256": digest(copd_selection),
                "copd_decision_threshold": 0.5,
                "test_protocol": "single temporal COPD evaluation and same-source clinical-only imaging-QC stress evaluation; no retuning afterward",
            },
        )
    else:
        calibration = json.loads((args.output / "calibration.json").read_text())
        fibrosis = task_rows(read_rows("stress_test"), "fibrosis")
        copd = task_rows(read_rows("temporal_test"), "copd")
        fpred, cpred = infer(fibrosis, True), infer(copd)
        radii = {
            name: value["radius_ml"]
            for name, value in calibration["modes"]["ct_missing"].items()
        }
        result = {
            **common,
            "status": "evaluated_once_after_lock",
            "fibrosis_quality_stress": fvc_models(fibrosis, fpred, radii),
            "fibrosis_predictions": fpred,
            "copd_temporal_metrics": copd_metrics(copd, cpred),
            "copd_predictions": cpred,
            "scope": "OSIC same-source CT-quality exclusions clinical-only; NHANES later-cycle BD-selected adults. Neither is external CT-COPD validation.",
        }
        save(expected_result, result)
    print(
        json.dumps(
            {"stage": args.stage, "output": str(expected_result), "status": "complete"}
        )
    )


if __name__ == "__main__":
    main()
