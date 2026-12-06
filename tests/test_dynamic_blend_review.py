"""Independent patient weighting, convex output and dependency checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.dynamic_blend import DynamicBlend, fit_convex_weights, objective
from lungct.sequential_monitor import TrajectoryMonitor


def monitor():
    return TrajectoryMonitor(
        {
            "baseline_sd_ml": 80,
            "slope_sd_ml_year": 120,
            "diffusion_sd_ml_year_1_5": 60,
            "measurement_sd_ml": 50,
        }
    )


def baseline():
    return {
        "patient_id": "p1",
        "baseline_fvc_ml": 3000,
        "baseline_week": -4,
        "landmark_week": 0,
    }


def blend():
    return DynamicBlend({"1": [0.3, 0.4, 0.3], "2": [0.1, 0.7, 0.2]}, monitor())


def test_smoothed_convex_loss_gradient_matches_finite_difference():
    predictions = np.asarray([[3, 2.8, 2.9], [2.9, 2.6, 2.7], [3.1, 2.7, 2.9]])
    truth, visit_weight = np.asarray([2.8, 2.75, 2.85]), np.asarray([0.25, 0.25, 0.5])
    weights = np.asarray([0.2, 0.4, 0.4])
    _, derivative = objective(weights, predictions, truth, visit_weight, 0.001, 1e-3)
    finite = []
    for perturbation in np.eye(3) * 1e-7:
        high = objective(
            weights + perturbation, predictions, truth, visit_weight, 0.001, 1e-3
        )[0]
        low = objective(
            weights - perturbation, predictions, truth, visit_weight, 0.001, 1e-3
        )[0]
        finite.append((high - low) / 2e-7)
    np.testing.assert_allclose(derivative, finite, atol=1e-7, rtol=1e-6)


def test_repeating_one_patients_visit_panel_does_not_reweight_that_patient():
    predictions = np.asarray(
        [[3000, 2700, 2800], [2900, 2600, 2750], [3100, 2800, 2900]], float
    )
    truth, ids = np.asarray([2800, 2750, 2900]), np.asarray(["a", "a", "b"])
    original, receipt = fit_convex_weights(predictions, truth, ids)
    repeat = np.asarray([0, 1, 0, 1, 2])
    duplicated, repeated_receipt = fit_convex_weights(
        predictions[repeat], truth[repeat], ids[repeat]
    )
    np.testing.assert_allclose(original, duplicated, atol=1e-6, rtol=0)
    assert receipt["training_patients"] == repeated_receipt["training_patients"] == 2
    assert receipt["training_score_is_unbiased_OOF_estimate"] is False
    assert (
        receipt["nuisance_monitor_parameters_fitted_on_all_training_patients"] is True
    )
    assert np.isclose(original.sum(), 1) and (original >= 0).all()


@pytest.mark.parametrize(
    "known,assessment,key",
    [
        ([{"week": 9, "fvc_ml": 2950}], 9, "1"),
        ([{"week": 9, "fvc_ml": 2950}, {"week": 22, "fvc_ml": 2860}], 22, "2"),
    ],
)
def test_output_is_hand_checked_convex_mixture_without_inherited_GP_intervals(
    known, assessment, key
):
    model, row, weeks = blend(), baseline(), [35, 48]
    result = model.predict(row, -0.2, known, weeks, assessment)
    static = 3000 - 200 * (np.asarray(weeks) + 4) / 52
    latest = np.full(2, known[-1]["fvc_ml"])
    updated = model.monitor.predict(row, -0.2, known, weeks, assessment)["mean_fvc_ml"]
    expected = np.column_stack([static, latest, updated]) @ model.weights[key]
    np.testing.assert_allclose(result["mean_fvc_ml"], expected, rtol=0, atol=1e-10)
    components = np.column_stack([static, latest, updated])
    assert (np.asarray(result["mean_fvc_ml"]) >= components.min(1) - 1e-10).all()
    assert (np.asarray(result["mean_fvc_ml"]) <= components.max(1) + 1e-10).all()
    assert (
        "GP-component bands are not blend prediction intervals"
        in result["uncertainty_status"]
    )
    assert not any("lower_90" in name or "upper_90" in name for name in result)


def test_future_fields_ignored_and_unavailable_PFT_rejected():
    model, row = blend(), baseline()
    known = [{"week": 9, "fvc_ml": 2950}]
    expected = model.predict(row, -0.2, known, [35, 48], 9)
    poisoned = {
        **row,
        "patient_id": "changed",
        "targets": [{"week": 35, "fvc_ml": 999999}],
        "label": 1,
        "prompt": "futureFVC99999",
    }
    assert model.predict(poisoned, -0.2, known, [35, 48], 9) == expected
    with pytest.raises(ValueError):
        model.predict(row, -0.2, [{"week": 10, "fvc_ml": 2950}], [35, 48], 9)
    for history in [
        [],
        [*known, {"week": 13, "fvc_ml": 2920}, {"week": 22, "fvc_ml": 2860}],
    ]:
        with pytest.raises(ValueError, match="exactly one or two"):
            model.predict(row, -0.2, history, [35, 48], 22)


def test_saved_blend_checks_weights_and_monitor_dependency_identity(tmp_path):
    model = blend()
    monitor_path, model_path = tmp_path / "monitor", tmp_path / "blend"
    model.monitor.save(monitor_path)
    model.save(model_path, monitor_path)
    known = [{"week": 9, "fvc_ml": 2950}]
    loaded = DynamicBlend.load(model_path)
    assert loaded.predict(baseline(), -0.2, known, [35, 48], 9) == model.predict(
        baseline(), -0.2, known, [35, 48], 9
    )
    noise = monitor_path / "noise_model.json"
    original = noise.read_bytes()
    noise.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Pinned trajectory-monitor"):
        DynamicBlend.load(model_path)
    noise.write_bytes(original)
    weights = model_path / "weights.json"
    weights.write_bytes(weights.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="weights changed"):
        DynamicBlend.load(model_path)
