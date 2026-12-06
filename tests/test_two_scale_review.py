"""Independent patient weighting, curve clocks and fitting-fold isolation."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import train_two_scale_forecast as trainer

from lungct.multi_encoder_fusion import clinical_features
from lungct.two_scale_forecast import (
    TwoScaleForecaster,
    parameter_penalties,
    robust_objective,
    time_basis,
    training_design,
)


def rows(count=12):
    result = []
    for i in range(count):
        baseline = 2800 + 100 * i
        times = [0.25, 0.5, 1.0] if i % 2 else [0.5]
        result.append(
            {
                "patient_id": f"patient{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_fvc_ml": baseline,
                "baseline_percent": 65 + 2 * i,
                "baseline_age": 55 + i,
                "baseline_sex": "Male" if i % 3 else "Female",
                "baseline_smoking_status": "Ex-smoker" if i % 2 else "Never smoked",
                "baseline_week": -4.0,
                "landmark_week": 0.0,
                "targets": [
                    {
                        "week": 52 * t - 4,
                        "elapsed_years": t,
                        "fvc_ml": baseline
                        + 1000 * (-0.1 * t + 0.04 * (1 - np.exp(-t / 0.25))),
                    }
                    for t in times
                ],
            }
        )
    return result


def candidate(kind="two_scale", loss="ridge", mode="clinical"):
    return {
        "kind": kind,
        "loss": loss,
        "slope_alpha": 2.0,
        "transient_alpha": 10.0 if kind == "two_scale" else None,
        "tau_weeks": 13.0 if kind == "two_scale" else None,
        "transient_features": mode if kind == "two_scale" else "none",
        "candidate_id": "review_fixed",
    }


@pytest.mark.parametrize("mode", ["clinical", "intercept"])
def test_exact_patient_visit_weighted_primal_reference(mode):
    records = rows()
    cfg = candidate(mode=mode)
    model = TwoScaleForecaster.fit(records, cfg, device="cpu")
    design, truth, weights, patient = training_design(
        records, model.mean, model.scale, cfg
    )
    for i in range(len(records)):
        assert weights[patient == i].sum() == pytest.approx(1)
    penalties = parameter_penalties(cfg)
    expected = np.linalg.solve(
        design.T @ (weights[:, None] * design) + np.diag(penalties),
        design.T @ (weights * truth),
    )
    np.testing.assert_allclose(model.coefficients, expected, rtol=1e-11, atol=1e-12)
    assert penalties[9] == cfg["slope_alpha"]  
    assert penalties[-1] == cfg["transient_alpha"]
    np.testing.assert_array_equal(model.mean, clinical_features(records).mean(0))


def test_huber_gradient_matches_finite_differences_with_patient_weights():
    rng = np.random.default_rng(44)
    design = rng.normal(size=(11, 5))
    truth, beta = rng.normal(size=11), rng.normal(size=5)
    weights, penalties = rng.uniform(0.1, 1, 11), rng.uniform(0.2, 4, 5)
    _, gradient = robust_objective(beta, design, truth, weights, penalties, 0.2)
    finite = np.empty(5)
    for j in range(5):
        perturbation = np.eye(5)[j] * 1e-6
        hi = robust_objective(
            beta + perturbation, design, truth, weights, penalties, 0.2
        )[0]
        lo = robust_objective(
            beta - perturbation, design, truth, weights, penalties, 0.2
        )[0]
        finite[j] = (hi - lo) / 2e-6
    np.testing.assert_allclose(gradient, finite, rtol=1e-6, atol=1e-7)


def test_baseline_clock_and_zero_anchor_with_later_assessment():
    records = rows(2)
    model = TwoScaleForecaster.fit(rows(), candidate(), device="cpu")
    records[0].update(baseline_week=13.0, landmark_week=26.0)
    records[1].update(baseline_week=-5.0, landmark_week=13.0)
    components = model.components(records)
    times = np.asarray([[0, 0.75, 1.25], [0, 0.75, 1.5]])
    predicted = model.predict(records, times)
    baseline = np.asarray([r["baseline_fvc_ml"] for r in records])
    expected = baseline[:, None] + 1000 * (
        components["annual_slope_liters"][:, None] * times
        + components["transient_liters"][:, None] * (1 - np.exp(-times / 0.25))
    )
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(predicted[:, 0], baseline)
    
    assert predicted.shape == (2, 3)


def test_inference_does_not_use_targets_identifiers_or_supplied_priors():
    model = TwoScaleForecaster.fit(rows(), candidate())
    ordinary = rows(2)
    poisoned = copy.deepcopy(ordinary)
    for record in poisoned:
        record.update(
            patient_id="unrelated",
            targets=[{"fvc_ml": 1e9}],
            prompt="future FVC1e9",
            fibrosis_prior=999,
            source_rows=[999],
        )
    np.testing.assert_array_equal(
        model.predict(ordinary, [0, 0.5, 1.2]), model.predict(poisoned, [0, 0.5, 1.2])
    )


def test_own_heldout_outcome_cannot_change_its_fold_prediction(monkeypatch):
    records = rows()
    cfg = {"device": "cpu", "huber_delta_liters": 0.2}
    captured = {}
    original = trainer.evaluate_model

    def capture(model, heldout):
        values = model.predict(heldout, [0.5, 1.0])
        for record, value in zip(heldout, values, strict=True):
            captured[record["patient_id"]] = value.copy()
        return original(model, heldout)

    monkeypatch.setattr(trainer, "evaluate_model", capture)
    trainer.cross_validate(records, [candidate()], cfg, 3, 33)
    expected = captured["patient0"].copy()
    modified = copy.deepcopy(records)
    for target in modified[0]["targets"]:
        target["fvc_ml"] += 900
    captured.clear()
    trainer.cross_validate(modified, [candidate()], cfg, 3, 33)
    np.testing.assert_array_equal(captured["patient0"], expected)
    fold = next(
        (fit, hold)
        for fit, hold in KFold(3, shuffle=True, random_state=33).split(records)
        if 0 in hold
    )
    assert 0 not in fold[0]


def test_saved_model_replay_and_fitted_state_tamper_rejection(tmp_path):
    model = TwoScaleForecaster.fit(rows(), candidate())
    model.save(tmp_path)
    np.testing.assert_array_equal(
        model.predict(rows(2), [0, 0.5, 1]),
        TwoScaleForecaster.load(tmp_path).predict(rows(2), [0, 0.5, 1]),
    )
    path = tmp_path / "model.npz"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="changed|checksum|identity"):
        TwoScaleForecaster.load(tmp_path)


@pytest.mark.parametrize("times", [[-0.1], [np.nan], [np.inf]])
def test_temporal_basis_rejects_invalid_forecast_time(times):
    with pytest.raises(ValueError):
        time_basis(times, candidate())
