"""Convex dynamic weights, patient weighting and explicit observation clocks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.dynamic_blend import DynamicBlend, fit_convex_weights, objective
from lungct.sequential_monitor import TrajectoryMonitor


def monitor():
    return TrajectoryMonitor(
        {
            "baseline_sd_ml": 160,
            "slope_sd_ml_year": 250,
            "diffusion_sd_ml_year_1_5": 250,
            "measurement_sd_ml": 120,
        }
    )


def blend():
    return DynamicBlend({"1": [0.2, 0.3, 0.5], "2": [0.1, 0.4, 0.5]}, monitor())


def record():
    return {
        "patient_id": "p0",
        "baseline_fvc_ml": 3000,
        "baseline_week": -4,
        "landmark_week": 0,
        "targets": [{"fvc_ml": 99999}],
    }


def test_mixture_is_convex_and_prioritizes_the_accurate_component():
    x = np.asarray([[1100, 1000, 1150], [1200, 1000, 1300]])
    w, fit = fit_convex_weights(x, [1000, 1000], ["a", "b"])
    assert np.all(w >= 0) and w.sum() == pytest.approx(1)
    assert w[1] > 0.999
    assert fit["fitting_patient_MAE_ml"] < 0.1
    assert not fit["training_score_is_unbiased_OOF_estimate"]


def test_duplicate_visits_do_not_increase_a_patients_loss_weight():
    x = np.asarray([[1000, 1100, 1200], [1200, 1000, 1400]])
    first, _ = fit_convex_weights(x, [1000, 1000], ["a", "b"])
    repeated = np.r_[np.repeat(x[:1], 20, axis=0), x[1:]]
    second, _ = fit_convex_weights(repeated, np.full(21, 1000), ["a"] * 20 + ["b"])
    np.testing.assert_allclose(first, second, atol=1e-6)


def test_smooth_objective_gradient_matches_finite_difference():
    x = np.asarray([[1.1, 0.9, 1.2], [1.5, 1.2, 1.3]])
    w = np.asarray([0.2, 0.3, 0.5])
    y = np.asarray([1.0, 1.2])
    p = np.asarray([0.5, 0.5])
    _, gradient = objective(w, x, y, p)
    numerical = np.asarray(
        [
            (
                objective(w + 1e-7 * np.eye(3)[i], x, y, p)[0]
                - objective(w - 1e-7 * np.eye(3)[i], x, y, p)[0]
            )
            / 2e-7
            for i in range(3)
        ]
    )
    np.testing.assert_allclose(gradient, numerical, atol=1e-7)


def test_predictions_use_only_available_history_and_no_future_outcome_fields():
    model = blend()
    row = record()
    past = [{"week": 4, "fvc_ml": 2900}]
    first = model.predict(row, -0.2, past, [8, 26], 4)
    poisoned = {
        **row,
        "patient_id": "different",
        "targets": [{"week": 26, "fvc_ml": 1}],
        "prompt": "future",
        "fibrosis_prior": 99999,
    }
    assert first == model.predict(poisoned, -0.2, past, [8, 26], 4)
    assert "model_based_lower_90_ml" not in first
    assert len(first["component_predictions_ml"]) == 3
    with pytest.raises(ValueError, match="available"):
        model.predict(row, -0.2, [{"week": 5, "fvc_ml": 2900}], [8], 4)
    with pytest.raises(ValueError, match="exactly one or two"):
        model.predict(row, -0.2, [], [8], 4)


def test_saved_weights_and_pinned_monitor_are_verified(tmp_path):
    parent = tmp_path / "monitor"
    monitor().save(parent)
    model = blend()
    path = tmp_path / "blend"
    model.save(path, parent)
    expected = model.predict(record(), -0.2, [{"week": 4, "fvc_ml": 2900}], [8], 4)
    assert (
        DynamicBlend.load(path).predict(
            record(), -0.2, [{"week": 4, "fvc_ml": 2900}], [8], 4
        )
        == expected
    )
    state = path / "weights.json"
    payload = json.loads(state.read_text())
    payload["1"] = [1, 0, 0]
    state.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="weights changed"):
        DynamicBlend.load(path)


@pytest.mark.parametrize(
    "weights",
    [
        {"1": [1, 0, 0]},
        {"1": [-1, 1, 1], "2": [0, 1, 0]},
        {"1": [0, 0, 0], "2": [0, 1, 0]},
    ],
)
def test_invalid_weight_simplexes_are_rejected(weights):
    with pytest.raises(ValueError):
        DynamicBlend(weights, monitor())
