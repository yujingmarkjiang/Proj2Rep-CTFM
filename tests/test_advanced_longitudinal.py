"""Analytic checks for native fitted longitudinal inference and timing."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.advanced_longitudinal import (
    fit_clinical_prior,
    forecast_joint,
    latent_kernel,
)
from lungct.trajectory import TrajectoryState


def record(patient="patient"):
    return {
        "patient_id": patient,
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_age": 70,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "baseline_week": -4,
        "landmark_week": 0,
        "targets": [{"week": 22, "fvc_ml": 2900}, {"week": 48, "fvc_ml": 2800}],
    }


def artifact():
    return {
        "clinical_mean": [0] * 9,
        "clinical_scale": [1] * 9,
        "clinical_coefficients": [0] * 9 + [-0.2],
        "measurement_sd_ml": 50,
        "slope_sd_ml_per_year": 100,
    }


@pytest.mark.parametrize("q", [0, 300**2])
def test_covariance_inference_matches_independent_kalman(q):
    model = artifact()
    model["process_noise_ml2_per_year3"] = q
    observations = [{"week": 7, "fvc_ml": 2900}, {"week": 12, "fvc_ml": 2880}]
    result = forecast_joint(record(), observations, [22, 48], model)
    reference = TrajectoryState(-4, 3000, -200, 50, 100, process_noise=q)
    for observation in observations:
        reference.observe(observation["week"], observation["fvc_ml"])
    expected = reference.forecast([22, 48])
    np.testing.assert_allclose(result["mean_ml"], expected["mean"], atol=1e-10)
    np.testing.assert_allclose(result["predictive_sd_ml"], expected["std"], atol=1e-10)


def test_gp_kernel_psd_baseline_anchor_and_duplicate_targets():
    model = {**artifact(), "gp_amplitude_ml": 150, "gp_length_years": 0.5}
    times = np.asarray([0, 0.01, 0.2, 0.8, 0.8, 1.5])
    covariance = latent_kernel(times, times, model)
    assert np.linalg.eigvalsh(covariance).min() > -1e-8
    assert covariance[0, 0] == 50**2
    np.testing.assert_allclose(covariance[3], covariance[4])
    forecast = forecast_joint(record(), [{"week": 7, "fvc_ml": 2900}], [22, 48], model)
    assert np.linalg.eigvalsh(forecast["latent_covariance_ml2"]).min() >= 0


def test_future_targets_not_read_and_known_outcome_changes_only_legal_updates():
    patient = record()
    del patient["targets"]
    a = forecast_joint(patient, [{"week": 7, "fvc_ml": 2900}], [22], artifact())
    b = forecast_joint(patient, [{"week": 7, "fvc_ml": 2800}], [22], artifact())
    assert a["mean_ml"][0] > b["mean_ml"][0]
    with pytest.raises(ValueError):
        forecast_joint(patient, [{"week": 23, "fvc_ml": 2900}], [22], artifact())
    with pytest.raises(ValueError):
        forecast_joint(patient, [{"week": -4, "fvc_ml": 3000}], [22], artifact())


def test_training_split_guard_and_baseline_only_scaler():
    patients = [record("a"), {**record("b"), "baseline_age": 80}]
    fitted = fit_clinical_prior(patients, 1)
    assert fitted["clinical_mean"][2] == pytest.approx(0.75)
    held = {**record("held"), "split": "test"}
    with pytest.raises(ValueError):
        fit_clinical_prior(patients + [held], 1)
    with pytest.raises(ValueError):
        fit_clinical_prior(patients + patients[:1], 1)


def test_nonfinite_clinical_and_noise_inputs_rejected():
    invalid = {**record(), "baseline_percent": float("nan")}
    with pytest.raises(ValueError):
        forecast_joint(invalid, [], [22], artifact())
    with pytest.raises(ValueError):
        latent_kernel([0, 1], [0, 1], {**artifact(), "gp_amplitude_ml": float("nan")})
