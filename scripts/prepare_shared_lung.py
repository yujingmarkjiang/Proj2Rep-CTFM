#!/usr/bin/env python3
"""Lock target-free two-task inputs and a separate patient calibration set."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.forecast import build_landmark_rows


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fibrosis_prompt(record):
    """Only information available at the clinical assessment enters text."""
    return (
        "Task: fibrosis lung-function monitoring. Estimate annual FVC change "
        "from the baseline clinical assessment and available CT prefix. "
        f"Age: {record['baseline_age']:g} years. "
        f"Sex: {record['baseline_sex']}. "
        f"Smoking: {record['baseline_smoking_status']}. "
        f"Baseline FVC: {record['baseline_fvc_ml']:g} mL. "
        f"Baseline FVC percent predicted: {record['baseline_percent']:.2f}. "
        f"Baseline measurement week relative to CT: {record['baseline_week']:g}. "
        f"Assessment week relative to CT: {record['landmark_week']:g}. "
        "Use the fibrosis output head."
    )


def copd_prompt(record):
    f = record["features"]
    values = {
        "Age in years": f["age_years"],
        "Female": f["female"],
        "Smoking status": f["smoking_status"],
        "Pre-bronchodilator FEV1 in mL": f["pre_fev1_ml"],
        "Pre-bronchodilator FVC in mL": f["pre_fvc_ml"],
        "Pre-bronchodilator FEV1/FVC": f["pre_fev1_fvc"],
        "Pre-bronchodilator peak flow in mL/s": f["pre_pef_ml_s"],
        "Pre-bronchodilator mid-expiratory flow in mL/s": f["pre_fef257_ml_s"],
        "Height in cm": f["height_cm"],
        "BMI": f["bmi"],
    }
    fields = " ".join(
        f"{k}: {'missing' if v is None else v}." for k, v in values.items()
    )
    return (
        "Task: persistent airflow-obstruction risk among adults selected for "
        "bronchodilator testing. Estimate the probability of a post-bronchodilator "
        "FEV1/FVC below 0.70 using only the pre-test clinical assessment. "
        + fields
        + " No CT is available. Use the COPD output head."
    )


def main():
    destination = Path("data/processed/shared_lung_v1")
    if (Path("results/shared_lung_v1") / "selection_lock.json").exists():
        raise RuntimeError("Shared study is frozen; do not regenerate its data or protocol")
    destination.mkdir(parents=True, exist_ok=True)
    cohort_path = Path("results/osic_forecast_20261114/cohort.json")
    feature_path = Path("results/encoder_benchmark/features/nv_reason/manifest.json")
    clinical_path = Path("data/raw/public/osic_fibrosis/train.csv")
    cohort = json.loads(cohort_path.read_text())
    features = {
        r["patient_id"]: r for r in json.loads(feature_path.read_text())["records"]
    }
    
    original_train = sorted(
        p for p, s in cohort["patient_split"].items() if s == "train"
    )
    rng = np.random.default_rng(20261116)
    calibration = set(rng.permutation(original_train)[:24].tolist())
    all_records, clinical_exclusions = build_landmark_rows(pd.read_csv(clinical_path))
    stress = sorted(r["patient_id"] for r in cohort["imaging_exclusions"])
    old_test = sorted(p for p, s in cohort["patient_split"].items() if s == "test")
    assert not (set(stress) & set(cohort["patient_split"]))
    outputs = {
        s: []
        for s in ["train", "validation", "calibration", "stress_test", "temporal_test"]
    }
    for record in all_records:
        patient = record["patient_id"]
        if patient in old_test:
            continue
        split = "stress_test" if patient in stress else cohort["patient_split"][patient]
        if patient in calibration:
            split = "calibration"
        targets = [
            t for t in record["targets"] if t["week"] - record["landmark_week"] <= 52
        ]
        if not targets:
            continue
        feature = features.get(patient)
        row = {
            **record,
            "task": "fibrosis",
            "split": split,
            "targets": targets,
            "prompt": fibrosis_prompt(record),
            "features_path": feature["features_path"] if feature else None,
            "features_sha256": feature["features_sha256"] if feature else None,
        }
        outputs[split].append(row)
    for split, filename in [
        ("train", "train"),
        ("validation", "validation"),
        ("temporal_test", "test"),
    ]:
        for line in (
            Path(f"data/processed/nhanes_copd/{filename}.jsonl")
            .read_text()
            .splitlines()
        ):
            record = json.loads(line)
            outputs[split].append(
                {
                    **record,
                    "task": "copd",
                    "split": split,
                    "prompt": copd_prompt(record),
                    "features_path": None,
                }
            )
    files = {}
    for split, rows in outputs.items():
        path = destination / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        files[split] = {
            "path": str(path),
            "sha256": sha256(path),
            "patients_by_task": dict(Counter(r["task"] for r in rows)),
            "patient_ids": [r["patient_id"] for r in rows],
        }
    protocol = {
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": 20261116,
        "files": files,
        "source_hashes": {
            str(p): sha256(p) for p in [cohort_path, feature_path, clinical_path]
        },
        "calibration_rule": "24 fixed random original-training patients reserved; never used for fitting or checkpoint selection",
        "fibrosis_horizon": "Observed visits strictly after assessment through 52 weeks after assessment; forecast anchored at actual baseline PFT week",
        "stress_group": "All 29 source imaging-QC exclusions, clinical-only; same-source quality stress test, not external validation",
        "stress_ids": stress,
        "previously_viewed_test_ids_excluded": old_test,
        "clinical_exclusions": clinical_exclusions,
        "copd_scope": "Quality A/B, age40-79, BD-selected/completed subgroup; post-BD ratio<0.70; cycle2007 train/2009 validation/2011 test",
        "feature_safety": "Text allowlists baseline/pre-BD fields only; targets separate; no patient identifiers or cycle in prompts",
        "evaluation_lock": "No temporal or stress predictions inspected before checkpoint/calibration/threshold lock",
    }
    Path("results/shared_lung_v1").mkdir(parents=True, exist_ok=True)
    Path("results/shared_lung_v1/data_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )
    config = {
        "train_jsonl": str(destination / "train.jsonl"),
        "validation_jsonl": str(destination / "validation.jsonl"),
        "model_dir": "models/pretrained/qwen3_1_7b",
        "output_dir": "results/shared_lung_v1/training",
        "checkpoint_dir": "checkpoints/shared_lung_v1",
        "max_epochs": 20,
        "per_device_batch_size": 4,
        "learning_rate": 0.0001,
        "max_tokens": 256,
        "seed": 20261116,
        "modality_dropout": 0.3,
    }
    Path("configs/shared_lung_v1.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({s: f["patients_by_task"] for s, f in files.items()}, indent=2))


if __name__ == "__main__":
    main()
