"""Synthetic CPU tests of patient separation and measurement-time forecasting."""
from __future__ import annotations

import copy
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from train_osic_forecast import (
    bootstrap_difference,
    patient_split,
    predict_slopes,
    ridge_fit,
    ridge_slopes,
    visits,
)


def record(patient, baseline_week=0, baseline_fvc=3000, targets=None):
    return {
        'patient_id': patient,
        'baseline_week': baseline_week,
        'landmark_week': max(0, baseline_week),
        'baseline_fvc_ml': baseline_fvc,
        'targets': targets or [{'week': max(0, baseline_week) + 26, 'fvc_ml': baseline_fvc - 50}],
    }


def test_patient_hash_split_is_order_independent_and_grouped():
    records = [record(f'patient-{i}') for i in range(147)]
    mapping = patient_split(records, seed=123)
    assert mapping == patient_split(list(reversed(records)), seed=123)
    assert Counter(mapping.values()) == {'train': 89, 'validation': 29, 'test': 29}
    assert set(mapping) == {r['patient_id'] for r in records}
    assert mapping != patient_split(records, seed=124)


def test_patient_split_rejects_too_small_cohort():
    with pytest.raises(ValueError, match='Too few'):
        patient_split([record(f'patient-{i}') for i in range(29)], seed=123)


def test_visits_keep_equal_patient_weight_and_actual_measurement_clock():
    rows = [record('early', baseline_week=-4, targets=[
        {'week': 1, 'fvc_ml': 2990}, {'week': 26, 'fvc_ml': 2900},
        {'week': 52, 'fvc_ml': 2800},
    ]), record('delayed', baseline_week=8, targets=[{'week': 34, 'fvc_ml': 2950}])]
    data = visits(rows)
    assert data['patient_index'].tolist() == [0, 0, 0, 1]
    assert data['landmarks'].tolist() == [0, 0, 0, 8]
    assert data['years'][0] == pytest.approx(5 / 52)
    assert data['years'][-1] == pytest.approx(0.5)
    for i in range(2):
        assert data['weights'][data['patient_index'] == i].sum() == pytest.approx(1.0)
    assert data['weights'].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1])
    np.testing.assert_allclose(predict_slopes(np.zeros(2), data), data['baseline'])


@pytest.mark.parametrize('baseline_week,target_week', [(-4, 0), (8, 8), (8, 7)])
def test_visits_reject_targets_not_strictly_after_landmark(baseline_week, target_week):
    with pytest.raises(ValueError, match='at/before'):
        visits([record('invalid', baseline_week=baseline_week,
                       targets=[{'week': target_week, 'fvc_ml': 2900}])])


def linear_fixture():
    features = np.asarray([[-1.0], [0.0], [1.0]])
    records = []
    for i, (x, baseline_week) in enumerate(zip(features[:, 0], [-4, 0, 8], strict=True)):
        baseline_fvc = 3000 - i * 200
        slope_litres = -0.1 + 0.08 * x
        landmark = max(0, baseline_week)
        targets = [{'week': landmark + horizon,
                    'fvc_ml': baseline_fvc + ((landmark + horizon - baseline_week) / 52) * 1000 * slope_litres}
                   for horizon in [26, 52, 78]]
        records.append(record(f'patient-{i}', baseline_week, baseline_fvc, targets))
    return features, records


def test_ridge_learns_anchored_linear_trajectory_in_litres_per_year():
    features, records = linear_fixture()
    model = ridge_fit(features, records, alpha=1e-10)
    np.testing.assert_allclose(ridge_slopes(model, features), [-0.18, -0.1, -0.02], atol=1e-9)
    data = visits(records)
    np.testing.assert_allclose(predict_slopes(ridge_slopes(model, features), data),
                               data['target'], atol=1e-6)
    unseen = visits([record('new', baseline_week=8, baseline_fvc=2700,
                            targets=[{'week': 34, 'fvc_ml': 2670}])])
    prediction = predict_slopes(ridge_slopes(model, np.asarray([[0.5]])), unseen)
    np.testing.assert_allclose(prediction, [2670], atol=1e-6)


def test_weighted_ridge_unchanged_by_replicating_all_visits_of_one_patient():
    features, records = linear_fixture()
    repeated = copy.deepcopy(records)
    repeated[0]['targets'] *= 4
    original = ridge_fit(features, records, alpha=10)
    duplicated = ridge_fit(features, repeated, alpha=10)
    np.testing.assert_allclose(original.coef_, duplicated.coef_, atol=1e-12)


def test_paired_bootstrap_uses_equal_patient_error_differences():
    _features, records = linear_fixture()
    records[0]['targets'] *= 3
    data = visits(records)
    result = bootstrap_difference(data['target'] + 5, data['target'] + 15,
                                  data, seed=123, samples=200)
    assert result['patients'] == 3
    assert result['mean_paired_patient_mae_difference_ml'] == pytest.approx(-10)
    assert result['ci95_ml'] == pytest.approx([-10, -10])
