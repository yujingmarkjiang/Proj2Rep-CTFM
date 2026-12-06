"""Analytic time/uncertainty checks for a research-only online FVC state."""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.trajectory import TrajectoryState, estimate_noise


def state(**kwargs):
    return TrajectoryState(
        baseline_week=kwargs.pop("baseline_week", -4),
        baseline_fvc_ml=3000,
        prior_slope_ml_per_year=-200,
        measurement_sd_ml=50,
        slope_sd_ml_per_year=100,
        **kwargs,
    )


def test_prior_uses_actual_baseline_week_and_observation_noise():
    model = state()
    forecast = model.forecast([-4, 22, 48])
    years = np.asarray([0, 0.5, 1])
    np.testing.assert_allclose(forecast["mean"], 3000 - 200 * years)
    expected_sd = np.sqrt(50**2 + years**2 * 100**2 + 50**2)
    np.testing.assert_allclose(forecast["std"], expected_sd)
    z = NormalDist().inv_cdf(0.95)
    np.testing.assert_allclose(forecast["lo"], forecast["mean"] - z * expected_sd)


def test_forecast_does_not_mutate_and_order_does_not_assimilate():
    model = state()
    mean, covariance, week = model.mean, model.covariance, model.week
    forward, reverse = model.forecast([0, 52]), model.forecast([52, 0])
    np.testing.assert_array_equal(forward["mean"], reverse["mean"][::-1])
    np.testing.assert_array_equal(model.mean, mean)
    np.testing.assert_array_equal(model.covariance, covariance)
    assert model.week == week
    
    model.mean[:] = 0
    model.covariance[:] = 0
    np.testing.assert_array_equal(model.mean, mean)


def test_clock_rejects_backwards_updates_and_forecasts():
    model = state().advance_to(10)
    with pytest.raises(ValueError):
        model.advance_to(9)
    with pytest.raises(ValueError):
        model.observe(9, 2800)
    with pytest.raises(ValueError):
        model.forecast([11, 9])
    assert model.week == 10


def test_future_observation_does_not_change_stored_earlier_forecast():
    model = state()
    previous = model.forecast([10])
    saved = previous["mean"].copy()
    model.observe(20, 2500)
    np.testing.assert_array_equal(previous["mean"], saved)
    with pytest.raises(ValueError):
        model.forecast([10])


def test_repeated_independent_measurements_reduce_uncertainty():
    model = state()
    original_variance = model.covariance[0, 0]
    for _ in range(8):
        model.observe(-4, 3000)
    assert model.covariance[0, 0] < original_variance
    assert model.forecast([-4])["std"][0] >= model.measurement_sd_ml


def test_new_pft_updates_slope_instead_of_only_shifting_intercept():
    model = state(baseline_week=0)
    original_slope = model.mean[1]
    model.observe(52, 2400)
    assert model.mean[1] < original_slope
    assert model.mean[0] < 2800


def test_irregular_updates_preserve_psd_covariance_and_white_acceleration_formula():
    model = state(baseline_week=0, process_noise=400)
    model.advance_to(26)
    transition = np.asarray([[1, 0.5], [0, 1]])
    expected = transition @ np.diag([50**2, 100**2]) @ transition.T
    expected += 400 * np.asarray([[0.5**3 / 3, 0.5**2 / 2], [0.5**2 / 2, 0.5]])
    np.testing.assert_allclose(model.covariance, expected)
    for week in [26, 26.1, 27, 51, 150, 151]:
        model.observe(week, 3000 - 200 * week / 52)
        np.testing.assert_allclose(model.covariance, model.covariance.T, atol=1e-12)
        assert np.linalg.eigvalsh(model.covariance).min() >= -1e-9


def test_noise_estimation_uses_training_only_and_expected_ols_units():
    records = [
        {
            "patient_id": "train-a",
            "split": "train",
            "baseline_week": -10,
            "baseline_fvc_ml": 3000,
            "targets": [{"week": 42, "fvc_ml": 2800}, {"week": 94, "fvc_ml": 2600}],
        },
        {
            "patient_id": "train-b",
            "split": "train",
            "baseline_week": 5,
            "baseline_fvc_ml": 3000,
            "targets": [{"week": 57, "fvc_ml": 2600}, {"week": 109, "fvc_ml": 2200}],
        },
    ]
    fitted = estimate_noise(records)
    assert fitted["measurement_sd_ml"] == 25
    assert fitted["mean_slope_ml_per_year"] == -300
    np.testing.assert_allclose(
        fitted["slope_sd_ml_per_year"], np.std([-200, -400], ddof=1)
    )
    assert fitted["training_patient_ids"] == ["train-a", "train-b"]
    assert not fitted["intervals_calibrated"]
    for partition_key in ("split", "partition", "fold_role", "role"):
        with pytest.raises(ValueError, match="training"):
            estimate_noise(
                [
                    *records,
                    {
                        "patient_id": "heldout",
                        "week": 0,
                        "fvc_ml": 3000,
                        partition_key: "test",
                    },
                ]
            )


def test_flat_training_observations_and_insufficient_time_information():
    estimate = estimate_noise(
        [
            {"patient_id": "a", "week": week, "fvc_ml": 3000 - 2 * week}
            for week in (0, 26, 52)
        ]
    )
    np.testing.assert_allclose(estimate["mean_slope_ml_per_year"], -104)
    assert estimate["slope_sd_ml_per_year"] == 100
    with pytest.raises(ValueError):
        estimate_noise([{"patient_id": "a", "week": 1, "fvc_ml": 3000}])


def test_invalid_noise_observations_and_intervals_rejected_without_advancing():
    with pytest.raises(ValueError):
        state(process_noise=-1)
    model = state()
    with pytest.raises(ValueError):
        model.observe(100, np.nan)
    assert model.week == -4
    with pytest.raises(ValueError):
        model.forecast([52], interval_level=1)
