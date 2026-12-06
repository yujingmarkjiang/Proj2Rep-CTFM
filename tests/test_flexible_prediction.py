"""Clinical time clocks and support flags for flexible-curve prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from predict_flexible_trajectory import curve_forecasts, encode_single_record


def clinical_record(**updates):
    return {
        "baseline_week": -13,
        "landmark_week": 0,
        "baseline_fvc_ml": 3200,
        **updates,
    }


def test_defaults_forecast_26_and_52_weeks_after_assessment_using_original_baseline():
    result = curve_forecasts(clinical_record(), -0.1, [0.2, -0.3, 0.4, -0.1])
    assert [x["week"] for x in result] == [26, 52]
    assert [x["weeks_after_assessment"] for x in result] == [26, 52]
    assert [x["years_after_baseline"] for x in result] == [0.75, 1.25]
    assert [x["mean_fvc_ml"] for x in result] == pytest.approx([3525, 2975])
    assert [x["terminal_residual_held_constant"] for x in result] == [False, True]
    assert not any(x["outside_52_week_assessment_horizon"] for x in result)


def test_later_assessment_does_not_reset_elapsed_time_or_fvc_anchor():
    result = curve_forecasts(
        clinical_record(baseline_week=13, landmark_week=26),
        -0.1,
        [0.2, -0.3, 0.4, -0.1],
    )
    assert [x["week"] for x in result] == [52, 78]
    assert [x["weeks_after_assessment"] for x in result] == [26, 52]
    assert [x["years_after_baseline"] for x in result] == [0.75, 1.25]
    assert [x["mean_fvc_ml"] for x in result] == pytest.approx([3525, 2975])


def test_nonlinear_curve_predictions_match_nodal_levels_interpolation_and_linear_tail():
    result = curve_forecasts(
        clinical_record(baseline_week=0),
        -0.1,
        [0.2, -0.3, 0.4, -0.1],
        weeks=[6.5, 13, 19.5, 26, 39, 52, 65],
    )
    assert [x["mean_fvc_ml"] for x in result] == pytest.approx(
        [3287.5, 3375, 3112.5, 2850, 3525, 3000, 2975]
    )
    assert [x["terminal_residual_held_constant"] for x in result] == [
        False, False, False, False, False, False, True
    ]


def test_final_knot_and_52_week_assessment_horizon_have_separate_boundaries():
    result = curve_forecasts(
        clinical_record(baseline_week=-26),
        -0.1,
        [0, 0, 0, 0.2],
        weeks=[26, 39, 52, 53],
    )
    assert [x["terminal_residual_held_constant"] for x in result] == [
        False, True, True, True
    ]
    assert [x["outside_52_week_assessment_horizon"] for x in result] == [
        False, False, False, True
    ]
    assert [x["abstain_from_interpretation"] for x in result] == [
        False, False, False, True
    ]
    
    
    longer = curve_forecasts(
        clinical_record(baseline_week=0), 0, [0, 0], weeks=[53], knots=(1, 2)
    )[0]
    assert not longer["terminal_residual_held_constant"]
    assert longer["outside_52_week_assessment_horizon"]
    assert longer["abstain_from_interpretation"]


@pytest.mark.parametrize("slope, expected", [(-6, 0), (-10, -2000)])
def test_nonpositive_forecast_is_preserved_and_abstains(slope, expected):
    result = curve_forecasts(
        clinical_record(baseline_week=0, baseline_fvc_ml=3000),
        slope,
        [0, 0, 0, 0],
        weeks=[26],
    )[0]
    assert result["mean_fvc_ml"] == expected
    assert result["nonpositive_prediction"]
    assert result["abstain_from_interpretation"]
    assert not result["outside_52_week_assessment_horizon"]


@pytest.mark.parametrize(
    "updates",
    [
        {"baseline_week": float("nan")},
        {"baseline_week": float("inf")},
        {"landmark_week": float("nan")},
        {"landmark_week": float("-inf")},
        {"baseline_fvc_ml": float("nan")},
        {"baseline_fvc_ml": float("inf")},
        {"baseline_fvc_ml": 0},
        {"baseline_fvc_ml": -100},
        {"baseline_week": 1, "landmark_week": 0},
        {"baseline_week": -13, "landmark_week": -1},
    ],
)
def test_invalid_baseline_assessment_clock_or_baseline_fvc_rejected(updates):
    with pytest.raises(ValueError, match="valid baseline FVC"):
        curve_forecasts(clinical_record(**updates), -0.1, [0, 0, 0, 0])


@pytest.mark.parametrize(
    "weeks",
    [[], 26, [[26, 52]], [float("nan")], [float("inf")], [-1], [0], [26, 0]],
)
def test_requested_weeks_must_be_finite_vector_strictly_after_assessment(weeks):
    with pytest.raises(ValueError, match="Forecast weeks"):
        curve_forecasts(clinical_record(), -0.1, [0, 0, 0, 0], weeks=weeks)


@pytest.mark.parametrize("slope", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_inherited_slope_rejected(slope):
    with pytest.raises(ValueError, match="Finite baseline and parent slope"):
        curve_forecasts(clinical_record(), slope, [0, 0, 0, 0])


@pytest.mark.parametrize(
    "coefficients", [[0, 0, 0], [0, 0, 0, np.nan], [0, 0, 0, np.inf]]
)
def test_nonfinite_or_wrong_size_nodal_coefficients_rejected(coefficients):
    with pytest.raises(ValueError, match="finite deviation coefficient"):
        curve_forecasts(clinical_record(), -0.1, coefficients)


def test_future_targets_and_outcomes_do_not_change_requested_curve():
    clean = clinical_record()
    poisoned = {
        **clean,
        "targets": [{"week": 26, "fvc_ml": 1e9}],
        "fvc_ml": -1e9,
        "target": {"post_fev1_ml": 1e9, "post_fvc_ml": 1},
        "label": 1,
    }
    assert curve_forecasts(clean, -0.1, [0.2, -0.3, 0.4, -0.1]) == curve_forecasts(
        poisoned, -0.1, [0.2, -0.3, 0.4, -0.1]
    )


@pytest.mark.parametrize("token_count", [256, 257])
def test_single_record_rejects_full_token_budget_before_gpu_delegate(
    monkeypatch, token_count
):
    from lungct import flexible_trajectory_v3

    record = {
        **clinical_record(),
        "patient_id": "baseline_case",
        "task": "fibrosis",
        "baseline_age": 65,
        "baseline_percent": 80,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
    }
    calls = []

    def tokenizer(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return {"input_ids": [1] * token_count}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Oversized baseline must not reach GPU encoding")

    monkeypatch.setattr(flexible_trajectory_v3, "encode_curve_records", forbidden)
    with pytest.raises(ValueError, match="supported fixed-layout token budget"):
        encode_single_record(object(), tokenizer, record, "cuda:99")
    assert len(calls) == 1
    assert calls[0][1] == {"add_special_tokens": True, "truncation": False}


def test_single_record_validates_baseline_before_tokenizing_and_fixed_gpu_delegate(
    monkeypatch,
):
    from lungct import flexible_trajectory_v3

    record = {
        **clinical_record(),
        "patient_id": "baseline_case",
        "task": "fibrosis",
        "baseline_age": 65,
        "baseline_percent": 80,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
    }
    poisoned = {
        **record,
        "prompt": "FUTURE_POISON " * 1000,
        "label": 9999,
        "targets": [{"week": 9999, "fvc_ml": 9999}],
        "target": {"post_fev1_fvc": 9999},
        "numeric_features": [9999] * 32,
        "fibrosis_prior": 9999,
        "copd_prior": 9999,
    }
    prompts, encoded_inputs = [], []
    model = object()
    expected = {"features": "mocked frozen baseline encoding"}

    def tokenizer(prompt, **kwargs):
        assert "FUTURE_POISON" not in prompt
        assert kwargs == {"add_special_tokens": True, "truncation": False}
        prompts.append(prompt)
        return {"input_ids": [1] * 255}

    def delegate(actual_model, actual_tokenizer, records, **kwargs):
        assert actual_model is model
        assert actual_tokenizer is tokenizer
        assert kwargs == {
            "batch_size": 8,
            "max_tokens": 256,
            "device": "cuda:99",
            "root": ROOT,
        }
        encoded_inputs.append(records)
        return [expected]

    monkeypatch.setattr(flexible_trajectory_v3, "encode_curve_records", delegate)
    assert encode_single_record(model, tokenizer, record, "cuda:99") is expected
    assert encode_single_record(model, tokenizer, poisoned, "cuda:99") is expected
    assert prompts[0] == prompts[1]
    assert encoded_inputs[0] == encoded_inputs[1]
    checked = encoded_inputs[1][0]
    assert checked["baseline_fvc_ml"] == record["baseline_fvc_ml"]
    assert checked["baseline_week"] == record["baseline_week"]
    assert not {"target", "targets", "label", "numeric_features", "fibrosis_prior"} & checked.keys()
