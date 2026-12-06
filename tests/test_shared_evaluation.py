import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.shared_evaluation import (
    decline_assessment,
    fibrosis_summary,
    simultaneous_radius,
)


def test_patient_max_conformal_counts_patients_not_visits():
    result = simultaneous_radius([[1] * 1000, [2], [3], [4]], coverage=0.60)
    assert result["order_statistic"] == 3
    assert result["radius_ml"] == 3
    assert result["calibration_patients"] == 4


def test_small_calibration_cannot_invent_finite_radius():
    assert simultaneous_radius([[100]], 0.90)["radius_ml"] is None
    with pytest.raises(ValueError):
        simultaneous_radius([[float("nan")]])


def test_summary_baseline_anchor_and_equal_patient_weight():
    records = [
        {
            "patient_id": "a",
            "baseline_fvc_ml": 3000,
            "targets": [{"week": 26, "elapsed_years": 0.5, "fvc_ml": 2800}] * 10,
        },
        {
            "patient_id": "b",
            "baseline_fvc_ml": 2000,
            "targets": [{"week": 52, "elapsed_years": 1, "fvc_ml": 1500}],
        },
    ]
    metrics, scores, rows = fibrosis_summary(records, [-0.2, -0.2], 200)
    assert rows[0]["mean_fvc_ml"] == 2900
    assert metrics["patient_weighted_mae_ml"] == 200
    assert metrics["patient_simultaneous_coverage"] == 0.5
    assert len(scores) == 2


def test_conformal_interval_does_not_claim_probability_calibration():
    out = decline_assessment(3000, 2700, 100, 200)
    assert out["gaussian_probability_uncalibrated"] == 0.5
    assert out["interval_relation_to_threshold"] == "overlaps"


def test_prompts_ignore_future_targets_and_post_bd_labels():
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_shared_lung.py"
    spec = importlib.util.spec_from_file_location("shared_prepare", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fibrosis = {
        "baseline_age": 60,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_week": -5,
        "landmark_week": 0,
        "targets": [{"fvc_ml": 123}],
    }
    before = module.fibrosis_prompt(fibrosis)
    fibrosis["targets"] = [{"fvc_ml": 999999}]
    assert module.fibrosis_prompt(fibrosis) == before
    features = {
        k: 1
        for k in [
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
    }
    record = {"features": features, "label": 1, "target": {"post_fev1_ml": 999999}}
    before = module.copd_prompt(record)
    record.update(label=0, target={"post_fev1_ml": 1234})
    assert module.copd_prompt(record) == before
