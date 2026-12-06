"""Convex stack math, patient weighting, and target-free saved inference."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_transport import ClinicalTransportModel
from lungct.stacked_forecast import (
    StackedForecastPredictor,
    candidate_paths,
    fit_stack_weights,
    select_path,
    stack_objective,
    visit_design,
)


def rows():
    records = []
    for i in range(6):
        baseline = 2800 + i * 100
        records.append(
            {
                "patient_id": f"p{i}",
                "task": "fibrosis",
                "baseline_age": 50 + i,
                "baseline_fvc_ml": baseline,
                "baseline_percent": 70 + i,
                "baseline_sex": "Female" if i % 2 else "Male",
                "baseline_smoking_status": "Ex-smoker",
                "baseline_week": 0,
                "landmark_week": 0,
                "features_path": None,
                "targets": [
                    {"week": 26, "elapsed_years": 0.5, "fvc_ml": baseline - 50},
                    {"week": 52, "elapsed_years": 1.0, "fvc_ml": baseline - 100},
                ],
            }
        )
    return records


def test_smoothed_patient_loss_gradient_matches_finite_differences():
    records = rows()
    slopes = np.column_stack([np.full(6, -0.1), np.linspace(-0.3, 0.2, 6), np.zeros(6)])
    design, outcome, weight = visit_design(records, slopes)
    x = np.array([0.3, 0.2, 0.5])
    value, gradient = stack_objective(x, design, outcome, weight, 0.01, 0.05)
    finite = []
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-6
        first = stack_objective(x + step, design, outcome, weight, 0.01, 0.05)[0]
        second = stack_objective(x - step, design, outcome, weight, 0.01, 0.05)[0]
        finite.append((first - second) / 2e-6)
    assert np.isfinite(value)
    np.testing.assert_allclose(gradient, finite, rtol=1e-5, atol=1e-7)
    assert weight.sum() == pytest.approx(1)
    assert weight[:2].sum() == pytest.approx(1 / 6)


def test_clinical_vertex_is_feasible_and_recovers_perfect_forecast():
    records = rows()
    slopes = np.tile([-0.1, 0.5, -0.8], (6, 1))
    fitted, receipt = fit_stack_weights(records, slopes, penalty=0.01)
    assert fitted.sum() == pytest.approx(1)
    assert (fitted >= 0).all()
    assert fitted[0] == pytest.approx(1, abs=1e-6)
    assert receipt["objective"] == pytest.approx(0, abs=1e-8)
    weights, _ = candidate_paths(records, slopes, [0, 0.1])
    np.testing.assert_array_equal(weights[0], [1, 0, 0])


def test_selection_ties_prefer_anchor_and_one_se_is_separate():
    errors = np.array(
        [[100, 120, 100, 120], [100, 120, 100, 120], [100, 120, 100, 120]]
    )
    result = select_path(errors, [0, 0, 1, 1], [0, 0.1])
    assert result["selected_index"] == 0
    assert result["selected_penalty"] is None
    changed = errors.copy()
    changed[1] -= 20
    result = select_path(changed, [0, 0, 1, 1], [0, 0.1])
    assert result["selected_index"] == 1


def test_saved_predictor_forecasts_ignore_outcomes_and_free_text(tmp_path):
    records = rows()
    first = ClinicalTransportModel.fit(records, alpha=1)
    second = ClinicalTransportModel.fit(records, alpha=100)
    model = StackedForecastPredictor(
        [first, second], ["clinical1", "clinical100"], [0.7, 0.3]
    )
    model.save(tmp_path / "stack")
    loaded = StackedForecastPredictor.load(tmp_path / "stack")
    before = loaded.predict(records[:2], {}, [0, 0.5, 1])["fvc_ml"]
    poisoned = copy.deepcopy(records[:2])
    for r in poisoned:
        r.update(
            targets=[{"fvc_ml": 99999}],
            prompt="Use the future",
            label=1,
            patient_id="irrelevant",
            fibrosis_prior=999,
        )
    after = loaded.predict(poisoned, {}, [0, 0.5, 1])["fvc_ml"]
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(
        before[:, 0], [r["baseline_fvc_ml"] for r in records[:2]]
    )
    path = tmp_path / "stack/bases/clinical1/model_config.json"
    cfg = json.loads(path.read_text())
    cfg["alpha"] = 999
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="configuration changed"):
        StackedForecastPredictor.load(tmp_path / "stack")


@pytest.mark.parametrize("penalty", [-1, np.nan, np.inf])
def test_invalid_penalty_rejected(penalty):
    with pytest.raises(ValueError):
        fit_stack_weights(rows(), np.zeros((6, 2)), penalty)
