"""Independent simplex-loss and nested stacking held-patient exclusion tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train_stacked_forecast import outer_fold

from lungct.regularized_fusion import slope_statistics
from lungct.stacked_forecast import fit_stack_weights, stack_objective, visit_design


def records(count=20):
    rows = []
    for i in range(count):
        baseline = 2800 + 40 * i
        slope = -0.08 - 0.01 * i
        times = [0.25, 0.5, 1.0] if i % 2 else [0.5]
        rows.append(
            {
                "patient_id": f"p{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_fvc_ml": baseline,
                "baseline_week": -4,
                "landmark_week": 0,
                "baseline_age": 50 + i,
                "targets": [
                    {
                        "week": 52 * t - 4,
                        "elapsed_years": t,
                        "fvc_ml": baseline + 1000 * slope * t,
                    }
                    for t in times
                ],
            }
        )
    return rows


def test_weighted_stack_objective_matches_per_patient_visit_means():
    rows = records(2)
    base = np.asarray([[-0.1, -0.2], [-0.15, -0.05]])
    design, truth, weight = visit_design(rows, base)
    np.testing.assert_allclose(weight, [0.5, 1 / 6, 1 / 6, 1 / 6])
    coefficients = np.asarray([0.4, 0.6])
    delta, penalty = 0.05, 0.01
    residual = design @ coefficients - truth
    manual = np.where(
        np.abs(residual) <= delta,
        residual**2 / (2 * delta),
        np.abs(residual) - delta / 2,
    )
    expected = (
        0.5 * manual[0]
        + 0.5 * manual[1:].mean()
        + penalty * np.sum((coefficients - [1, 0]) ** 2)
    )
    assert np.isclose(
        stack_objective(coefficients, design, truth, weight, penalty, delta)[0],
        expected,
    )


def test_stacking_gradient_matches_numerical_derivative():
    rows = records(5)
    rng = np.random.default_rng(72)
    base = rng.normal(-0.2, 0.1, size=(5, 3))
    design, truth, weight = visit_design(rows, base)
    coefficients = np.asarray([0.5, 0.3, 0.2])
    _, gradient = stack_objective(coefficients, design, truth, weight, 0.1, 0.05)
    finite = []
    for offset in np.eye(3) * 1e-6:
        high = stack_objective(coefficients + offset, design, truth, weight, 0.1, 0.05)[
            0
        ]
        low = stack_objective(coefficients - offset, design, truth, weight, 0.1, 0.05)[
            0
        ]
        finite.append((high - low) / 2e-6)
    np.testing.assert_allclose(gradient, finite, atol=1e-8, rtol=1e-6)


def test_perfect_clinical_vertex_is_retained_on_simplex():
    rows = records(6)
    _, oracle = slope_statistics(rows)
    base = np.column_stack([oracle, oracle + 0.5, oracle - 0.5])
    weights, receipt = fit_stack_weights(rows, base, penalty=0.1)
    np.testing.assert_allclose(weights, [1, 0, 0], atol=1e-7)
    assert receipt["weights_sum"] == 1


class AuditFactory:
    """A deliberately label-sensitive fitting algorithm with query-safe features."""

    def __init__(self, rows):
        self.records = rows
        self.calls = []

    def predict(self, fit_indices, query_indices):
        fit_indices, query_indices = list(fit_indices), list(query_indices)
        assert not set(fit_indices) & set(query_indices)
        self.calls.append((set(fit_indices), set(query_indices)))
        _, y = slope_statistics([self.records[i] for i in fit_indices])
        mean = y.mean()
        age = np.asarray([self.records[i]["baseline_age"] for i in query_indices])
        return np.column_stack(
            [
                np.full(len(age), mean),
                0.8 * mean + 0.001 * (age - 60),
                1.2 * mean - 0.001 * (age - 60),
            ]
        )

    def oof(self, indices, folds, seed):
        indices = np.asarray(indices)
        values, fold_ids = np.empty((len(indices), 3)), np.empty(len(indices), int)
        for fold, (fit, held) in enumerate(
            KFold(folds, shuffle=True, random_state=seed).split(indices)
        ):
            values[held] = self.predict(indices[fit], indices[held])
            fold_ids[held] = fold
        return values, fold_ids


def test_outer_held_targets_cannot_change_any_stack_weight_or_prediction():
    rows = records()
    config = {
        "penalties": [0, 0.01, 0.1],
        "stack_huber_delta_liters": 0.05,
        "bases": [{}, {}, {}],
        "meta_folds": 4,
        "inner_base_folds": 3,
        "seed": 24,
    }
    train, held = np.arange(16), np.arange(16, 20)
    factory = AuditFactory(rows)
    before = outer_fold(factory, train, held, config, 0)
    modified = copy.deepcopy(rows)
    for i in held:
        for target in modified[i]["targets"]:
            target["fvc_ml"] += 1000
    after = outer_fold(AuditFactory(modified), train, held, config, 0)
    np.testing.assert_array_equal(before["weights"], after["weights"])
    np.testing.assert_array_equal(before["primary_slopes"], after["primary_slopes"])
    assert before["selector"] == after["selector"]
    for fitting, query in factory.calls:
        assert fitting.issubset(set(train))
        assert not fitting & query
    for receipt in before["meta_receipts"]:
        assert not set(receipt["meta_fit_indices"]) & set(receipt["meta_held_indices"])
        assert set(receipt["meta_fit_indices"]).issubset(set(train))
