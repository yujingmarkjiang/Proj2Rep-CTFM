"""Harmonized inputs, patient weighting, robust fitting and artifact identity."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from train_clinical_transport import read_comet, read_osic, select_candidate

from lungct.clinical_transport import (
    ClinicalTransportModel,
    baseline_features,
    evaluate_slopes,
    observed_targets,
    slope_statistics,
)


def records(count=12):
    result = []
    for i in range(count):
        baseline = 2600 + 75 * i
        result.append(
            {
                "patient_id": f"p{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_age": 55 + i,
                "baseline_sex": "Female" if i % 2 else "Male",
                "baseline_fvc_ml": baseline,
                "baseline_percent": 55 + 2 * i,
                "baseline_smoking_status": "Ex-smoker" if i % 3 else "Never smoked",
                "baseline_week": -4,
                "landmark_week": 0,
                "targets": [
                    {"week": 22, "elapsed_years": 0.5, "fvc_ml": baseline - 150},
                    {"week": 48, "elapsed_years": 1, "fvc_ml": baseline - 300},
                ],
            }
        )
    return result


def test_ever_smoker_harmonization_preserves_unknown_current_former():
    rows = records(3)
    rows[0]["baseline_smoking_status"] = "Never smoked"
    rows[1]["baseline_smoking_status"] = "Currently smokes"
    rows[2]["baseline_smoking_status"] = "Ex-smoker"
    comet = copy.deepcopy(rows)
    for i, row in enumerate(comet):
        row["baseline_ever_smoker"] = int(i != 0)
        row["baseline_smoking_status"] = "Ever smoked; current/former unspecified"
    np.testing.assert_array_equal(baseline_features(rows), baseline_features(comet))
    assert baseline_features(rows)[:, -1].tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    "updates",
    [
        {"baseline_fvc_ml": 0},
        {"baseline_percent": np.nan},
        {"baseline_age": np.inf},
        {"baseline_sex": "Unknown"},
        {"baseline_ever_smoker": 2},
        {"baseline_smoking_status": "ever"},
        {"task": "copd"},
    ],
)
def test_invalid_baseline_values_rejected(updates):
    with pytest.raises(ValueError):
        baseline_features([{**records(1)[0], **updates}])


def test_sufficient_statistics_match_equal_patient_visit_objective():
    rows = records(2)
    rows[1]["targets"] = rows[1]["targets"][:1]
    w, b = slope_statistics(rows)
    np.testing.assert_allclose(w, [0.625, 0.25])
    np.testing.assert_allclose(b, [-0.1875, -0.075])
    
    model = ClinicalTransportModel.fit(rows, alpha=100, device="cpu")
    np.testing.assert_allclose(model.slopes(rows), -0.3, atol=1e-12)


def test_original_baseline_clock_is_kept_and_inference_has_exact_anchor():
    rows = records()
    model = ClinicalTransportModel.fit(rows, alpha=1, device="cpu")
    output = model.predict(rows, [0, 0.5, 1])
    baseline = np.array([r["baseline_fvc_ml"] for r in rows])
    np.testing.assert_array_equal(output[:, 0], baseline)
    np.testing.assert_allclose(output[:, 1], baseline - 150, atol=1e-9)
    np.testing.assert_allclose(output[:, 2], baseline - 300, atol=1e-9)
    np.testing.assert_allclose(observed_targets(rows)[0][0], [0.5, 1])


def test_predictions_ignore_labels_targets_prompt_identifiers_and_scanner_metadata():
    rows = records()
    model = ClinicalTransportModel.fit(rows, device="cpu")
    poisoned = copy.deepcopy(rows)
    for row in poisoned:
        row.update(
            patient_id="poison",
            prompt="future death",
            targets=object(),
            label=np.nan,
            dlco_decline_15=1,
            baseline_dlco_percent_predicted=np.nan,
            features_path="/not/read.npy",
            nifti_spacing=object(),
            split="test",
        )
    np.testing.assert_array_equal(model.slopes(rows), model.slopes(poisoned))
    np.testing.assert_array_equal(
        model.predict(rows, [0.5, 1]), model.predict(poisoned, [0.5, 1])
    )


def test_robust_visit_huber_limits_one_patient_outlier():
    rows = records()
    for row in rows:
        row.update(
            baseline_fvc_ml=3000,
            baseline_percent=70,
            baseline_age=65,
            baseline_sex="Male",
            baseline_smoking_status="Ex-smoker",
        )
        row["targets"] = [{"week": 48, "elapsed_years": 1, "fvc_ml": 3000}]
    rows[-1]["targets"][0]["fvc_ml"] = 8000
    ridge = ClinicalTransportModel.fit(rows, "ridge", alpha=1, device="cpu")
    huber = ClinicalTransportModel.fit(
        rows, "huber", alpha=1, huber_delta_liters=0.2, device="cpu"
    )
    assert abs(huber.slopes(rows)[0]) < 0.03
    assert abs(ridge.slopes(rows)[0]) > 0.4
    assert huber.fit_details["robust_iterations"] > 0


def test_evaluation_weights_patients_not_visit_rows():
    rows = records(2)
    for target in rows[0]["targets"]:
        target["fvc_ml"] = rows[0]["baseline_fvc_ml"]
    rows[1]["targets"] = [
        {"week": 48, "elapsed_years": 1, "fvc_ml": rows[1]["baseline_fvc_ml"] + 1000}
    ]
    result = evaluate_slopes(rows, np.zeros(2))
    assert result["metrics"]["patient_weighted_mae_ml"] == 500
    assert result["metrics"]["visits"] == 3
    assert result["metrics"]["patient_weighted_rmse_ml"] == pytest.approx(
        np.sqrt(500000)
    )


def test_saved_state_roundtrip_and_checksum_tamper(tmp_path):
    rows = records()
    model = ClinicalTransportModel.fit(rows, "huber", alpha=0.1, device="cpu")
    model.save(tmp_path / "model")
    loaded = ClinicalTransportModel.load(tmp_path / "model")
    np.testing.assert_array_equal(loaded.slopes(rows), model.slopes(rows))
    with (tmp_path / "model/clinical_model.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="state changed"):
        ClinicalTransportModel.load(tmp_path / "model")


def test_scaler_is_fitted_only_to_explicit_training_rows():
    rows = records()
    fitting, holdout = rows[:8], rows[8:]
    model = ClinicalTransportModel.fit(fitting, device="cpu")
    np.testing.assert_array_equal(model.mean, baseline_features(fitting).mean(0))
    frozen = model.mean.copy()
    for row in holdout:
        row["baseline_age"] = 9999
    model.slopes(holdout)
    np.testing.assert_array_equal(model.mean, frozen)


@pytest.mark.parametrize("times", [[-1], [np.nan], [np.inf], [[0.5], [1.0]]])
def test_invalid_prediction_times_rejected(times):
    rows = records(3)
    model = ClinicalTransportModel.fit(rows, device="cpu")
    with pytest.raises(ValueError):
        model.predict(rows, times)


def test_patient_error_selection_uses_only_passed_oof_matrix():
    candidates = [{"family": "ridge", "alpha": 1}, {"family": "huber", "alpha": 10}]
    assert select_candidate([[20, 40], [5, 10]], candidates) == 1
    with pytest.raises(ValueError):
        select_candidate([[np.nan, 5], [1, 2]], candidates)


def test_readers_reject_wrong_split_and_non_comet_source(tmp_path):
    row = records(1)[0]
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert len(read_osic(path, "train", 1)) == 1
    with pytest.raises(ValueError):
        read_osic(path, "validation", 1)
    with pytest.raises(ValueError):
        read_osic(path, "test", 1)
    with pytest.raises(ValueError):
        read_comet(path, 1)
