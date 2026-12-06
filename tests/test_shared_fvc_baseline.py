"""Shared-study baseline weighting, timing and leakage boundaries."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_shared_fvc_baseline import (
    clinical,
    evaluate_slopes,
    fit_baseline,
    fit_coefficients,
    predict_slopes,
    save_fit,
)


def patient(identifier, split, *, baseline=3000, age=60, slope=-200, baseline_week=0):
    return {
        "patient_id": identifier,
        "task": "fibrosis",
        "split": split,
        "baseline_fvc_ml": baseline,
        "baseline_percent": 80,
        "baseline_age": age,
        "baseline_week": baseline_week,
        "landmark_week": max(0, baseline_week),
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "targets": [{"week": baseline_week + 52, "fvc_ml": baseline + slope}],
    }


def datasets():
    train = [
        patient("train-a", "train", age=50, slope=-100),
        patient("train-b", "train", age=60, slope=-200),
        patient("train-c", "train", age=70, slope=-300),
    ]
    validation = [
        patient("val-a", "validation", baseline=2500, age=55, slope=-150),
        patient("val-b", "validation", baseline=3500, age=65, slope=-250),
    ]
    return train, validation


def test_equal_patient_weight_survives_different_numbers_of_observations():
    first = patient("a", "train", slope=-200)
    second = patient("b", "train", slope=200)
    original, _ = fit_coefficients(np.ones((2, 1)), [first, second], 0.1)
    changed = copy.deepcopy(first)
    
    
    times = [0.5, np.sqrt(1.75)]
    changed["targets"] = [{"week": 52 * t, "fvc_ml": 3000 - 200 * t} for t in times]
    more_observations, _ = fit_coefficients(np.ones((2, 1)), [changed, second], 0.1)
    np.testing.assert_allclose(original, more_observations, atol=1e-14)
    np.testing.assert_allclose(original, [0], atol=1e-14)


def test_prediction_times_are_anchored_to_actual_pft_not_ct_landmark():
    record = patient("a", "validation", baseline_week=-26, slope=-200)
    metrics, _, predictions = evaluate_slopes([record], [-0.2])
    assert predictions[0]["target_week"] == 26
    assert predictions[0]["elapsed_years"] == 1
    assert predictions[0]["prediction_ml"] == 2800
    assert metrics["patient_weighted_mae_ml"] == 0
    record["targets"][0]["elapsed_years"] = 0.5
    with pytest.raises(ValueError, match="actual PFT"):
        evaluate_slopes([record], [-0.2])


def test_scaler_is_training_only_and_alpha_uses_equal_patient_validation_mae():
    train, validation = datasets()
    validation[0]["baseline_age"] = 130
    model, metrics, patients, _ = fit_baseline(train, validation)
    np.testing.assert_allclose(
        model["clinical_mean"], np.asarray([clinical(r) for r in train]).mean(0)
    )
    assert model["scaler_fit_patients"] == 3
    assert not model["validation_used_for_coefficients_or_scaler"]
    expected = min(
        metrics["candidate_validation_metrics"],
        key=lambda row: (row["patient_weighted_mae_ml"], row["alpha"]),
    )
    assert model["selected_alpha"] == expected["alpha"]
    assert metrics["validation_clinical"]["patient_weighted_mae_ml"] == pytest.approx(
        np.mean([row["mae_ml"] for row in patients])
    )
    assert model["train_residual_sd_ml"] >= 25
    assert not model["intervals_or_risk_calibrated"]


def test_exported_slopes_replay_and_never_read_followup_or_images(tmp_path):
    train, validation = datasets()
    model, metrics, patients, predictions = fit_baseline(train, validation)
    checkpoint, result = tmp_path / "checkpoint", tmp_path / "result"
    save_fit(model, metrics, patients, predictions, checkpoint, result)

    class BaselineOnly(dict):
        def __getitem__(self, key):
            if key in ("targets", "features_path", "prompt"):
                raise AssertionError(
                    "Future targets, images and text are not clinical predictors"
                )
            return super().__getitem__(key)

    target_free = [
        BaselineOnly(
            {
                key: value
                for key, value in r.items()
                if key not in ("targets", "split", "task")
            }
        )
        for r in validation
    ]
    slopes = predict_slopes(target_free, checkpoint)
    np.testing.assert_allclose(
        slopes, [row["slope_1000ml_per_year"] for row in patients]
    )
    assert predict_slopes([], checkpoint).shape == (0,)
    with pytest.raises(ValueError, match="not empty"):
        save_fit(model, metrics, patients, predictions, checkpoint, result)


def test_invalid_saved_standardization_cannot_produce_a_prediction(tmp_path):
    np.savez(
        tmp_path / "model.npz",
        clinical_mean=np.zeros(9),
        clinical_scale=np.zeros(9),
        coefficients=np.zeros(10),
    )
    with pytest.raises(ValueError, match="Invalid saved"):
        predict_slopes([patient("a", "train")], tmp_path)


def test_partition_overlap_and_nontraining_fit_are_rejected():
    train, validation = datasets()
    validation[0]["patient_id"] = train[0]["patient_id"]
    with pytest.raises(ValueError, match="disjoint"):
        fit_baseline(train, validation)
    train, validation = datasets()
    train[0]["split"] = "calibration"
    with pytest.raises(ValueError, match="only train"):
        fit_baseline(train, validation)


def test_baseline_only_covariate_allowlist_ignores_followup_percent():
    record = patient("a", "train")
    before = clinical(record)
    record["targets"][0].update(percent_descriptive_only=100000, fvc_ml=1)
    record["features_path"] = "/must/not/open"
    record["prompt"] = "future outcomes must never be clinical features"
    np.testing.assert_array_equal(clinical(record), before)
