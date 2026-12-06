"""Research endpoint, support gates and prospective covariance calculations."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lungct.monitoring import (
    MonitoringPolicy,
    assess_forecast_support,
    build_monitoring_report,
    candidate_measurement_information,
    candidate_measurement_information_from_joint_covariance,
    relative_fvc_decline_risk,
)
from lungct.trajectory import TrajectoryState


def test_decline_risk_has_known_gaussian_threshold_and_monotonicity():
    values = [relative_fvc_decline_risk(mean, 100, 3000) for mean in (2500, 2700, 2900)]
    assert (
        values[0]["model_based_probability"]
        > values[1]["model_based_probability"]
        > values[2]["model_based_probability"]
    )
    assert values[1]["model_based_probability"] == 0.5
    assert values[1]["threshold_fvc_ml"] == 2700
    assert (
        relative_fvc_decline_risk(2900, 200, 3000)["model_based_probability"]
        > values[2]["model_based_probability"]
    )
    assert relative_fvc_decline_risk(2700, 100, 3200)["model_based_probability"] > 0.5
    assert (
        relative_fvc_decline_risk(2700, 100, 3000, 0.20)["model_based_probability"]
        < 0.5
    )
    assert not values[0]["probability_calibrated"]
    assert "not sustained decline" in values[0]["scope"]


def test_zero_sd_observation_is_a_deterministic_crossing():
    assert relative_fvc_decline_risk(2700, 0, 3000)["model_based_probability"] == 1
    assert relative_fvc_decline_risk(2700.1, 0, 3000)["model_based_probability"] == 0


@pytest.mark.parametrize(
    "mean,sd,reference,decline",
    [
        (np.nan, 20, 3000, 0.1),
        (2700, -1, 3000, 0.1),
        (2700, 20, 0, 0.1),
        (2700, 20, 3000, 1),
        (2700, 20, 3000, 0),
    ],
)
def test_invalid_risk_inputs_are_rejected(mean, sd, reference, decline):
    with pytest.raises(ValueError):
        relative_fvc_decline_risk(mean, sd, reference, decline)


def test_calibrated_interval_is_not_converted_into_calibrated_probability():
    risk = relative_fvc_decline_risk(
        2700,
        100,
        3000,
        interval_lower_ml=2600,
        interval_upper_ml=2800,
        interval_method="patient_conformal",
    )
    assert risk["interval_threshold_relation"] == "interval_spans_threshold"
    assert risk["interval_method"] == "patient_conformal"
    assert risk["model_based_probability"] == 0.5
    assert not risk["probability_calibrated"]
    assert (
        relative_fvc_decline_risk(
            2600, 100, 3000, interval_lower_ml=2500, interval_upper_ml=2700
        )["interval_threshold_relation"]
        == "entire_interval_at_or_below_threshold"
    )
    assert (
        relative_fvc_decline_risk(
            2800, 100, 3000, interval_lower_ml=2701, interval_upper_ml=2900
        )["interval_threshold_relation"]
        == "entire_interval_above_threshold"
    )
    with pytest.raises(ValueError):
        relative_fvc_decline_risk(2700, 100, 3000, interval_lower_ml=2600)
    with pytest.raises(ValueError):
        relative_fvc_decline_risk(
            2700, 100, 3000, interval_lower_ml=2800, interval_upper_ml=2600
        )


def flag_codes(support):
    return {flag["code"] for flag in support["flags"]}


def test_research_horizon_limits_are_inclusive_and_negative_horizons_fail():
    for lead in (4, 52):
        result = assess_forecast_support(
            forecast_week=10 + lead, as_of_week=10, pft_quality="accepted"
        )
        assert not result["abstain"]
    for lead in (0, 3.9, 52.1):
        result = assess_forecast_support(forecast_week=10 + lead, as_of_week=10)
        assert result["abstain"]
        assert "outside_declared_horizon" in flag_codes(result)
    with pytest.raises(ValueError, match="precede"):
        assess_forecast_support(forecast_week=9, as_of_week=10)


def test_missing_required_inputs_and_unassessed_quality_have_explicit_reasons():
    support = assess_forecast_support(
        forecast_week=12,
        as_of_week=0,
        input_values={"age": 60, "percent": np.nan, "sex": ""},
        required_fields=("age", "percent", "sex", "fvc"),
    )
    missing = next(
        flag for flag in support["flags"] if flag["code"] == "missing_required_inputs"
    )
    assert missing["fields"] == ["percent", "sex", "fvc"]
    assert all(flag["reason"] for flag in support["flags"])
    assert support["abstain"]
    quality = next(
        flag for flag in support["flags"] if flag["code"] == "pft_quality_unassessed"
    )
    assert not quality["abstain"]
    strict = assess_forecast_support(
        forecast_week=12,
        as_of_week=0,
        policy=MonitoringPolicy(require_pft_quality=True),
    )
    assert strict["abstain"]
    assert assess_forecast_support(
        forecast_week=12, as_of_week=0, pft_quality="unsupported"
    )["abstain"]


def test_ct_quality_time_and_age_are_gated_only_for_image_models():
    policy = MonitoringPolicy(max_ct_age_weeks=26)
    stale = assess_forecast_support(
        forecast_week=40,
        as_of_week=30,
        uses_ct=True,
        ct_week=0,
        ct_quality="accepted",
        policy=policy,
    )
    assert stale["ct_age_at_as_of_weeks"] == 30
    assert "ct_older_than_declared_support" in flag_codes(stale)
    assert stale["abstain"]
    future = assess_forecast_support(
        forecast_week=40, as_of_week=30, uses_ct=True, ct_week=31, ct_quality="accepted"
    )
    assert "future_ct_input" in flag_codes(future)
    missing = assess_forecast_support(forecast_week=40, as_of_week=30, uses_ct=True)
    assert {"missing_ct_time", "unsupported_or_unassessed_ct_quality"} <= flag_codes(
        missing
    )
    clinical = assess_forecast_support(
        forecast_week=40,
        as_of_week=30,
        uses_ct=False,
        ct_week=31,
        ct_quality="unsupported",
        policy=policy,
    )
    assert not clinical["abstain"]
    assert clinical["ct_age_at_as_of_weeks"] is None


def test_width_gate_is_explicit_and_cannot_silently_pass_without_interval():
    policy = MonitoringPolicy(max_interval_width_ml=500)
    missing = assess_forecast_support(forecast_week=12, as_of_week=0, policy=policy)
    assert "interval_width_unassessable" in flag_codes(missing)
    assert missing["abstain"]
    wide = assess_forecast_support(
        forecast_week=12,
        as_of_week=0,
        policy=policy,
        interval_lower_ml=2200,
        interval_upper_ml=2801,
    )
    assert "interval_too_wide" in flag_codes(wide)
    boundary = assess_forecast_support(
        forecast_week=12,
        as_of_week=0,
        policy=policy,
        interval_lower_ml=2200,
        interval_upper_ml=2700,
    )
    assert not boundary["abstain"]
    assert not boundary["gate_thresholds_clinically_validated"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_lead_weeks": -1},
        {"min_lead_weeks": 52},
        {"max_lead_weeks": np.inf},
        {"max_interval_width_ml": 0},
        {"max_ct_age_weeks": -2},
    ],
)
def test_invalid_policy_rejected(kwargs):
    with pytest.raises(ValueError):
        MonitoringPolicy(**kwargs)


def make_state(process_noise=2000):
    return (
        TrajectoryState(
            baseline_week=-4,
            baseline_fvc_ml=3000,
            prior_slope_ml_per_year=-200,
            measurement_sd_ml=50,
            slope_sd_ml_per_year=150,
            process_noise=process_noise,
        )
        .observe(3, 2900)
        .advance_to(6)
    )


def test_information_gain_matches_actual_kalman_covariance_with_process_noise():
    state = make_state()
    covariance = state.covariance.copy()
    report = candidate_measurement_information(
        covariance,
        state.week,
        state.measurement_sd_ml,
        [10, 18, 32, 58],
        58,
        state.process_noise,
    )
    assert not report["future_measurement_values_used"]
    assert report["status"] == "candidate_measurement_schedule_analysis"
    assert "not a medical" in report["scope"]
    prior_variance = state.forecast([58])["std"][0] ** 2
    for row in report["candidates"]:
        for hypothetical_value in (1000, 3000, 5000):
            updated = make_state().observe(row["candidate_week"], hypothetical_value)
            target_variance = updated.forecast([58])["std"][0] ** 2
            np.testing.assert_allclose(
                row["target_independent_observation_variance_before_ml2"],
                prior_variance,
            )
            np.testing.assert_allclose(
                row["expected_target_independent_observation_variance_after_ml2"],
                target_variance,
            )
            np.testing.assert_allclose(
                row["expected_posterior_state_covariance_at_candidate"],
                updated.covariance,
            )
            assert (
                0
                <= row["expected_variance_reduction_ml2"]
                <= row["target_latent_variance_before_ml2"]
            )
            assert (
                row["expected_target_independent_observation_variance_after_ml2"]
                >= 50**2
            )
            assert (
                np.linalg.eigvalsh(
                    row["expected_posterior_state_covariance_at_target"]
                ).min()
                >= -1e-8
            )
    np.testing.assert_array_equal(state.covariance, covariance)


def test_candidate_order_is_independent_and_values_are_not_an_api_input():
    state = make_state()
    args = (state.covariance, state.week, state.measurement_sd_ml)
    forward = candidate_measurement_information(
        *args, [10, 18, 32], 58, state.process_noise
    )
    reverse = candidate_measurement_information(
        *args, [32, 18, 10], 58, state.process_noise
    )
    assert forward["candidates"] == reverse["candidates"][::-1]
    assert (
        forward["candidate_weeks_ranked_by_expected_variance_reduction"]
        == reverse["candidate_weeks_ranked_by_expected_variance_reduction"]
    )
    assert (
        "fvc_ml" not in inspect.signature(candidate_measurement_information).parameters
    )
    assert (
        "observations"
        not in inspect.signature(
            candidate_measurement_information_from_joint_covariance
        ).parameters
    )


def test_generic_joint_covariance_uses_candidate_target_cross_covariance():
    
    joint = np.asarray([[400, 0, 10], [0, 100, 80], [10, 80, 100]])
    report = candidate_measurement_information_from_joint_covariance(
        [4, 8], 12, joint, 25, 0
    )
    np.testing.assert_allclose(
        report["candidates"][0]["expected_variance_reduction_ml2"], 10**2 / 425
    )
    np.testing.assert_allclose(
        report["candidates"][1]["expected_variance_reduction_ml2"], 80**2 / 125
    )
    assert report["candidate_weeks_ranked_by_expected_variance_reduction"] == [8, 4]
    noisy = candidate_measurement_information_from_joint_covariance(
        [4, 8], 12, joint, 100, 0
    )
    assert (
        noisy["candidates"][1]["expected_variance_reduction_ml2"]
        < report["candidates"][1]["expected_variance_reduction_ml2"]
    )


def test_deterministic_latent_state_has_zero_information_gain():
    report = candidate_measurement_information(np.zeros((2, 2)), 0, 50, [4, 8], 12)
    assert all(
        row["expected_variance_reduction_ml2"] == 0 for row in report["candidates"]
    )
    assert report["candidate_weeks_ranked_by_expected_variance_reduction"] == [4, 8]


@pytest.mark.parametrize(
    "candidates,target",
    [
        ([], 52),
        ([0], 52),
        ([-1], 52),
        ([53], 52),
        ([4, 4], 52),
        ([4], 0),
        ([np.nan], 52),
    ],
)
def test_invalid_information_horizons_rejected(candidates, target):
    with pytest.raises(ValueError):
        candidate_measurement_information(np.eye(2), 0, 50, candidates, target)


@pytest.mark.parametrize(
    "covariance",
    [
        np.asarray([[1, 2], [2, 1]]),
        np.asarray([[1, 0], [1, 1]]),
        np.asarray([[np.nan, 0], [0, 1]]),
        np.eye(3),
    ],
)
def test_non_psd_or_invalid_state_covariance_rejected(covariance):
    with pytest.raises(ValueError):
        candidate_measurement_information(covariance, 0, 50, [4], 12)


def test_monitoring_report_does_not_use_future_outcome_fields():
    forecast = {
        "week": 12,
        "mean_fvc_ml": 2700,
        "observation_sd_ml": 100,
        "lower_fvc_ml": 2500,
        "upper_fvc_ml": 2900,
        "interval_method": "patient_conformal",
    }
    result = build_monitoring_report(3000, 0, [forecast])
    altered = build_monitoring_report(
        3000,
        0,
        [{**forecast, "future_observed_fvc_ml": "must never parse", "target": None}],
    )
    assert result == altered
    assert not result["clinical_validation"]
    assert not result["forecasts"][0]["decline_risk"]["probability_calibrated"]
    assert result["forecasts"][0]["decline_risk"]["model_based_probability"] == 0.5
    abstained = build_monitoring_report(3000, 0, [{**forecast, "week": 60}])
    assert (
        abstained["forecasts"][0]["risk_reporting_status"]
        == "abstain_from_interpretation"
    )
    with pytest.raises(ValueError):
        build_monitoring_report(3000, 0, [])
    with pytest.raises(ValueError):
        build_monitoring_report(3000, 0, [forecast], support_context={"as_of_week": 10})


@pytest.fixture
def saved_clinical_trajectory(tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "selected_development_model.json").write_text(
        json.dumps({"candidate": "clinical", "dimensions": 0})
    )
    (directory / "locked_config.json").write_text("{}")
    coefficients = np.zeros(10)
    coefficients[-1] = -0.2
    np.savez(
        directory / "selected_development_model.npz",
        clinical_mean=np.zeros(9),
        clinical_scale=np.ones(9),
        coefficients=coefficients,
    )
    (directory / "final_training_noise.json").write_text(
        json.dumps(
            {
                "measurement_sd_ml": 50,
                "slope_sd_ml_per_year": 100,
                "process_noise": 1000,
            }
        )
    )
    (directory / "advanced_model.json").write_text(
        json.dumps(
            {
                "clinical_mean": np.zeros(9).tolist(),
                "clinical_scale": np.ones(9).tolist(),
                "clinical_coefficients": coefficients.tolist(),
                "measurement_sd_ml": 50,
                "slope_sd_ml_per_year": 100,
                "process_noise_ml2_per_year3": 1000,
                "family": "local_linear_trend",
                "scope": "Synthetic fitted parameters for covariance equivalence check",
            }
        )
    )
    record = {
        "patient_id": "research-example",
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_age": 60,
        "baseline_week": -4,
        "landmark_week": 0,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
    }
    return directory, record


def test_saved_trajectory_monitoring_uses_no_future_pft_values(
    saved_clinical_trajectory,
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from predict_monitoring import predict_monitoring

    directory, record = saved_clinical_trajectory
    original = predict_monitoring(record, [12], directory)
    future = predict_monitoring(
        {**record, "updates": [{"week": 20, "fvc_ml": "never parse"}]}, [12], directory
    )
    assert original["forecasts"] == future["forecasts"]
    assert original["measurement_information"] == future["measurement_information"]
    assert future["trajectory"]["future_pft_updates_ignored"] == 1
    assert [
        row["candidate_week"]
        for row in original["measurement_information"]["candidates"]
    ] == [4, 8, 12]
    assert len(original["measurement_information"]["excluded_candidate_delays"]) == 2
    assert not original["provenance"]["future_covariates_or_targets_used"]


def test_saved_trajectory_information_abstains_for_unsupported_fixed_target(
    saved_clinical_trajectory,
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from predict_monitoring import predict_monitoring

    directory, record = saved_clinical_trajectory
    unsupported = predict_monitoring(record, [60], directory)
    assert unsupported["forecasts"][0]["support"]["abstain"]
    assert (
        unsupported["measurement_information"]["status"]
        == "candidate_measurement_analysis_unavailable"
    )
    assert (
        unsupported["measurement_information"]["reason"]
        == "fixed_target_outside_declared_horizon"
    )
    assert unsupported["measurement_information"]["candidates"] == []


def test_advanced_kernel_and_kalman_wrappers_agree_without_future_values(
    saved_clinical_trajectory,
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from predict_monitoring import predict_advanced_monitoring, predict_monitoring

    directory, record = saved_clinical_trajectory
    record["updates"] = [
        {"week": 3, "fvc_ml": 2850},
        {"week": 60, "fvc_ml": "never parse"},
    ]
    state = predict_monitoring(record, [10, 32, 58], directory, as_of_week=6)
    advanced = predict_advanced_monitoring(
        record, [10, 32, 58], directory / "advanced_model.json", as_of_week=6
    )
    assert advanced["advanced_forecast"]["future_pft_updates_ignored"] == 1
    assert advanced["advanced_forecast"]["known_pft_updates_used"] == 1
    assert not advanced["provenance"]["future_covariates_or_targets_used"]
    for state_row, advanced_row in zip(
        state["forecasts"], advanced["forecasts"], strict=True
    ):
        np.testing.assert_allclose(
            state_row["decline_risk"]["model_based_probability"],
            advanced_row["decline_risk"]["model_based_probability"],
        )
    for state_row, advanced_row in zip(
        state["measurement_information"]["candidates"],
        advanced["measurement_information"]["candidates"],
        strict=True,
    ):
        np.testing.assert_allclose(
            state_row["expected_variance_reduction_ml2"],
            advanced_row["expected_variance_reduction_ml2"],
        )
        np.testing.assert_allclose(
            state_row["expected_target_independent_observation_variance_after_ml2"],
            advanced_row["expected_target_independent_observation_variance_after_ml2"],
        )


def test_advanced_gp_monitoring_supports_duplicate_target_in_joint_covariance(
    saved_clinical_trajectory,
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from predict_monitoring import predict_advanced_monitoring

    directory, record = saved_clinical_trajectory
    path = directory / "advanced_model.json"
    artifact = json.loads(path.read_text())
    artifact.update(
        {"family": "matern_gp", "gp_amplitude_ml": 150, "gp_length_years": 0.5}
    )
    path.write_text(json.dumps(artifact))
    record["targets"] = "never read future outcomes"
    report = predict_advanced_monitoring(record, [52], path, as_of_week=0)
    assert report["measurement_information"]["candidates"][-1]["candidate_week"] == 52
    assert all(
        row["expected_variance_reduction_ml2"] >= 0
        for row in report["measurement_information"]["candidates"]
    )
    assert report["measurement_information"]["covariance_model"] == "matern_gp"
