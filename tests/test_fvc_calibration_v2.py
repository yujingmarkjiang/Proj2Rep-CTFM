"""Analytic and independence invariants for continuous forecast diagnostics."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lungct.fvc_calibration_v2 import continuous_fvc_diagnostics


def test_known_observed_on_prediction_line_and_bias_convention():
    predicted = np.arange(1000, 5000, 100, dtype=float)
    observed = 300 + 0.8 * predicted
    report = continuous_fvc_diagnostics(observed, predicted, repetitions=200)
    line = report["point"]["ols_observed_on_predicted"]
    assert line["intercept_ml"] == pytest.approx(300)
    assert line["slope"] == pytest.approx(0.8)
    assert line["residual_sd_around_line_ml"] == pytest.approx(0, abs=1e-10)
    assert report["point"]["mean_prediction_minus_observed_ml"] == pytest.approx(
        (predicted - observed).mean()
    )
    assert report["point"][
        "calibration_in_the_large_observed_minus_predicted_ml"
    ] == pytest.approx((observed - predicted).mean())
    assert report["uncertainty"]["intervals"]["ols_slope"] == pytest.approx([0.8, 0.8])
    assert report["forecasts_recalibrated"] is False
    json.dumps(report, allow_nan=False)


def test_diagnostics_are_invariant_to_consistent_unit_rescaling():
    predicted = np.linspace(1000, 4000, 40)
    observed = 250 + 0.9 * predicted + np.sin(np.arange(40)) * 70
    first = continuous_fvc_diagnostics(observed, predicted, seed=3, repetitions=200)
    scaled = continuous_fvc_diagnostics(
        observed / 1000,
        predicted / 1000,
        seed=3,
        repetitions=200,
        prediction_bin_edges_ml=np.asarray([1000, 2000, 3000, 4000, 5000]) / 1000,
    )
    for key in ("mean_prediction_minus_observed_ml", "mae_ml", "rmse_ml"):
        assert scaled["point"][key] == pytest.approx(first["point"][key] / 1000)
        assert scaled["uncertainty"]["intervals"][key] == pytest.approx(
            np.asarray(first["uncertainty"]["intervals"][key]) / 1000
        )
    assert scaled["point"]["ols_observed_on_predicted"]["slope"] == pytest.approx(
        first["point"]["ols_observed_on_predicted"]["slope"]
    )
    assert scaled["point"]["ols_observed_on_predicted"][
        "intercept_ml"
    ] == pytest.approx(
        first["point"]["ols_observed_on_predicted"]["intercept_ml"] / 1000
    )
    assert [b["patients"] for b in first["residual_pattern"]["bins"]] == [
        b["patients"] for b in scaled["residual_pattern"]["bins"]
    ]


def test_constant_prediction_does_not_invent_calibration_slope():
    actual = np.arange(2000, 2040, dtype=float)
    report = continuous_fvc_diagnostics(actual, np.full(40, 2100.0), repetitions=200)
    assert report["point"]["ols_observed_on_predicted"]["slope"] is None
    assert report["point"]["ols_observed_on_predicted"]["intercept_ml"] is None
    assert report["uncertainty"]["intervals"]["ols_slope"] is None
    assert (
        report["uncertainty"]["intervals"]["mean_prediction_minus_observed_ml"]
        is not None
    )
    assert report["uncertainty"]["valid_OLS_repetitions"] == 0
    json.dumps(report, allow_nan=False)


def test_numerically_indistinguishable_predictions_do_not_invent_slope():
    actual = np.arange(2000, 2020, dtype=float)
    predicted = 2500 + np.arange(20) * np.spacing(2500.0)
    report = continuous_fvc_diagnostics(actual, predicted, repetitions=0)
    assert report["point"]["ols_observed_on_predicted"]["slope"] is None


def test_constant_outcome_has_identifiable_zero_slope():
    report = continuous_fvc_diagnostics(
        np.full(30, 2400.0), np.arange(1000, 4000, 100), repetitions=0
    )
    line = report["point"]["ols_observed_on_predicted"]
    assert line["slope"] == 0
    assert line["intercept_ml"] == 2400


@pytest.mark.parametrize("patients", [1, 2, 3, 19])
def test_tiny_cohort_is_descriptive_with_no_confidence_interval(patients):
    report = continuous_fvc_diagnostics(
        np.arange(patients) + 2000, np.arange(patients) + 2100, repetitions=200
    )
    assert report["uncertainty"]["status"] == "intervals_suppressed"
    assert all(value is None for value in report["uncertainty"]["intervals"].values())
    assert report["point"]["mae_ml"] == 100


def test_any_singleton_site_suppresses_intervals_without_dropping_patient():
    actual = np.arange(40) + 2000
    report = continuous_fvc_diagnostics(
        actual, actual + np.arange(40), ["A"] * 39 + ["B"], repetitions=200
    )
    assert report["point"]["patients"] == 40
    assert report["support"]["site_counts"] == {"A": 39, "B": 1}
    assert report["uncertainty"]["singleton_sites"] == 1
    assert all(value is None for value in report["uncertainty"]["intervals"].values())


def test_fixed_site_bootstrap_preserves_original_patient_weighting():
    
    
    actual = np.arange(40) * 10 + 2000
    errors = np.r_[np.full(30, 100), np.full(10, -100)]
    report = continuous_fvc_diagnostics(
        actual, actual + errors, ["A"] * 30 + ["B"] * 10, repetitions=300
    )
    assert report["point"]["mean_prediction_minus_observed_ml"] == 50
    assert report["uncertainty"]["intervals"][
        "mean_prediction_minus_observed_ml"
    ] == pytest.approx([50, 50])
    assert "not transport" in report["uncertainty"]["target"]


def test_fixed_prediction_bin_boundaries_and_empty_bins():
    predicted = np.asarray([-10, 999, 1000, 2000, 6000], dtype=float)
    observed = np.asarray([100, 900, 950, 1900, 5900], dtype=float)
    report = continuous_fvc_diagnostics(observed, predicted, repetitions=0)
    bins = report["residual_pattern"]["bins"]
    assert [row["patients"] for row in bins] == [2, 1, 1, 0, 0, 1]
    assert bins[0]["lower_inclusive_ml"] is None
    assert bins[-1]["upper_exclusive_ml"] is None
    assert bins[3]["mean_observed_fvc_ml"] is None
    assert report["support"]["nonpositive_prediction_count"] == 1
    assert sum(row["patients"] for row in bins) == len(observed)


def test_seed_replay_and_no_mutation_of_inputs():
    observed = np.arange(40) * 50.0 + 1500
    predicted = observed + np.sin(np.arange(40)) * 100
    sites = ["A"] * 20 + ["B"] * 20
    before = copy.deepcopy((observed, predicted, sites))
    first = continuous_fvc_diagnostics(
        observed, predicted, sites, seed=8, repetitions=200
    )
    second = continuous_fvc_diagnostics(
        observed, predicted, sites, seed=8, repetitions=200
    )
    assert first == second
    np.testing.assert_array_equal(observed, before[0])
    np.testing.assert_array_equal(predicted, before[1])
    assert sites == before[2]


def test_many_degenerate_OLS_resamples_suppress_only_slope_intervals():
    predicted = np.r_[np.full(39, 2200.0), 2300.0]
    actual = np.arange(40) + 2000
    report = continuous_fvc_diagnostics(actual, predicted, seed=42, repetitions=400)
    assert report["point"]["ols_observed_on_predicted"]["slope"] is not None
    assert 0 < report["uncertainty"]["valid_OLS_repetitions"] < 380
    assert report["uncertainty"]["intervals"]["ols_slope"] is None
    assert report["uncertainty"]["intervals"]["mae_ml"] is not None


@pytest.mark.parametrize(
    "actual,predicted,kwargs",
    [
        ([], [], {}),
        ([2000], [2000, 2100], {}),
        ([[2000]], [[2000]], {}),
        ([2000, np.nan], [2000, 2100], {}),
        ([2000, 2100], [2000, np.inf], {}),
        ([0, 2000], [2000, 2100], {}),
        ([True, True], [2000, 2100], {}),
        ([2000, 2100], [2000, 2100], {"sites": ["A"]}),
        ([2000, 2100], [2000, 2100], {"sites": ["A", ""]}),
        ([2000, 2100], [2000, 2100], {"sites": ["A", None]}),
        ([2000, 2100], [2000, 2100], {"prediction_bin_edges_ml": [2000, 1000]}),
        ([2000, 2100], [2000, 2100], {"prediction_bin_edges_ml": [1000, 1000]}),
        ([2000, 2100], [2000, 2100], {"repetitions": True}),
        ([2000, 2100], [2000, 2100], {"repetitions": 10}),
        ([2000, 2100], [2000, 2100], {"minimum_ci_patients": 3}),
        ([2000, 2100], [2000, 2100], {"seed": -1}),
    ],
)
def test_invalid_or_unaligned_inputs_fail_without_silent_deletion(
    actual, predicted, kwargs
):
    with pytest.raises((ValueError, TypeError)):
        continuous_fvc_diagnostics(actual, predicted, **kwargs)


def test_masked_missingness_is_not_silently_removed():
    observed = np.ma.array([2000, 2100], mask=[False, True])
    with pytest.raises(ValueError, match="missing"):
        continuous_fvc_diagnostics(observed, [2100, 2200])
