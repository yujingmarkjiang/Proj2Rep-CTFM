"""Synthetic patient-CV and time-causality checks, without clinical outcomes."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import benchmark_encoders as benchmark


def fixture(n=15):
    rng = np.random.default_rng(17)
    clinical = rng.normal(size=(n, 3))
    images = rng.normal(size=(n, 5))
    records = []
    for i in range(n):
        slope = -0.1 + 0.03 * clinical[i, 0] + 0.01 * images[i, 0]
        baseline = 3000 + 100 * clinical[i, 1]
        records.append({'patient_id': f'patient-{i}', 'baseline_week': 0,
                        'baseline_fvc_ml': baseline, 'landmark_week': 0,
                        'targets': [{'week': week, 'fvc_ml': baseline + 1000 * slope * week / 52}
                                    for week in [4, 8, 16, 52]]})
    return clinical, images, records


def configuration():
    return {'seed': 11, 'inner_folds': 3, 'pca_components': 2, 'pca_whiten': True,
            'clinical_penalties': [0.1, 10.0], 'image_penalties': [1.0, 100.0],
            'state_updates': [0, 1, 2], 'state_forecast_lead_weeks': [4, 52],
            'state_interval_level': 0.9, 'state_process_noise': 0.0}


def test_patient_folds_cover_development_indices_once_and_ignore_input_order():
    ids = [f'patient-{i}' for i in range(18)]
    development = np.arange(15)
    first = benchmark.folds(development, ids, 5, seed=11)
    second = benchmark.folds(development[::-1], ids, 5, seed=11)
    assert sorted(np.concatenate(first).tolist()) == development.tolist()
    assert all(set(x) <= set(development) for x in first)
    for x, y in zip(first, second, strict=True):
        np.testing.assert_array_equal(x, y)


def test_scaling_and_whitened_pca_ignore_prediction_subjects():
    clinical, images, _records = fixture()
    train, held = np.arange(12), np.asarray([14, 12, 13])
    original = benchmark.fit_features(clinical, images, train, held, configuration())
    altered_clinical, altered_images = clinical.copy(), images.copy()
    altered_clinical[held] += 1e6
    altered_images[held] -= 1e6
    altered = benchmark.fit_features(altered_clinical, altered_images, train, held, configuration())
    np.testing.assert_allclose(original[0], altered[0])
    np.testing.assert_allclose(original[2], altered[2])
    np.testing.assert_allclose(original[4].mean_, clinical[train].mean(0))
    np.testing.assert_allclose(original[5].mean_, images[train].mean(0))
    np.testing.assert_allclose(original[6].components_, altered[6].components_)
    np.testing.assert_allclose(original[2].var(0, ddof=1), np.ones(2), atol=1e-10)


def test_block_ridge_matches_explicit_patient_weighted_penalties():
    clinical, images, records = fixture(n=6)
    c = np.column_stack([clinical[:, 0], np.ones(6)])
    z = images[:, :2]
    records[0]['targets'] *= 3
    ac, ai = 2.0, 8.0
    transformed = benchmark.design(c, z, ac, ai)
    coefficient = benchmark.fit_slope(transformed, records, ac)
    matrix = np.column_stack([c, z])
    rows, target, weights = [], [], []
    for x, record in zip(matrix, records, strict=True):
        for point in record['targets']:
            dt = (point['week'] - record['baseline_week']) / 52
            rows.append(x * dt)
            target.append((point['fvc_ml'] - record['baseline_fvc_ml']) / 1000)
            weights.append(1 / len(record['targets']))
    rows, target, weights = np.asarray(rows), np.asarray(target), np.asarray(weights)
    expected = np.linalg.solve(rows.T @ (weights[:, None] * rows) + np.diag([ac, ac, ai, ai]),
                               rows.T @ (weights * target))
    actual = coefficient.copy()
    actual[2:] *= np.sqrt(ac / ai)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    reference = Ridge(alpha=ac, fit_intercept=False).fit(
        np.column_stack([rows[:, :2], rows[:, 2:] * np.sqrt(ac / ai)]),
        target, sample_weight=weights)
    np.testing.assert_allclose(coefficient, reference.coef_, atol=1e-12)


def test_outer_outcomes_do_not_select_inner_penalties_or_coefficients():
    clinical, images, records = fixture()
    train, held = np.arange(12), np.asarray([14, 12, 13])
    first = benchmark.search('image', images, clinical, records, train, held, configuration())
    changed = copy.deepcopy(records)
    for i in held:
        for point in changed[i]['targets']:
            point['fvc_ml'] += 10000
    second = benchmark.search('image', images, clinical, changed, train, held, configuration())
    assert first['clinical_penalty'] == second['clinical_penalty']
    assert first['image_penalty'] == second['image_penalty']
    assert first['inner_mae_ml'] == second['inner_mae_ml']
    assert first['patient_indices'] == held.tolist()
    np.testing.assert_allclose(first['coefficients'], second['coefficients'])
    np.testing.assert_allclose(first['slopes'], second['slopes'])
    assert first['patient_mae_ml'] != second['patient_mae_ml']


def sequential_fixture(records):
    return [{'outer_fold': 0, 'candidate': 'clinical', 'inner_mae_ml': 11,
             'dimensions': 0, 'patient_indices': [2], 'slopes': [-0.1]},
            {'outer_fold': 0, 'candidate': 'image', 'inner_mae_ml': 10,
             'dimensions': 5, 'patient_indices': [2], 'slopes': [-0.2]}]


def test_sequential_predictions_use_only_already_observed_subject_measurements():
    _clinical, _images, records = fixture(n=3)
    outputs = sequential_fixture(records)
    original = benchmark.sequential_rows(outputs, records, {0: np.asarray([0, 1])}, configuration())
    future_changed = copy.deepcopy(records)
    future_changed[2]['targets'][-1]['fvc_ml'] += 10000
    mutated = benchmark.sequential_rows(outputs, future_changed, {0: np.asarray([0, 1])}, configuration())
    for a, b in zip(original, mutated, strict=True):
        assert a['prediction_ml'] == b['prediction_ml']
    observed_changed = copy.deepcopy(records)
    observed_changed[2]['targets'][0]['fvc_ml'] -= 300
    changed = benchmark.sequential_rows(outputs, observed_changed, {0: np.asarray([0, 1])}, configuration())
    key = lambda row: (row['model'], row['updates'], row['target_week'])
    first = {key(row): row for row in original}
    other = {key(row): row for row in changed}
    assert first['selected_state', 0, 16]['prediction_ml'] == other['selected_state', 0, 16]['prediction_ml']
    assert first['selected_state', 1, 16]['prediction_ml'] != other['selected_state', 1, 16]['prediction_ml']
    assert first['frozen_selected_state', 1, 16]['prediction_ml'] == other['frozen_selected_state', 1, 16]['prediction_ml']
    assert all(row['selected_encoder'] == 'image' for row in original)
    assert all(row['target_week'] > row['forecast_landmark_week'] for row in original)


def test_common_future_targets_match_across_all_update_counts():
    _clinical, _images, records = fixture(n=3)
    rows = benchmark.sequential_rows(sequential_fixture(records), records,
                                      {0: np.asarray([0, 1])}, configuration())
    common = {count: {row['target_week'] for row in rows
                      if row['model'] == 'selected_state' and row['updates'] == count
                      and row['common_future_target']} for count in [0, 1, 2]}
    assert common == {0: {16, 52}, 1: {16, 52}, 2: {16, 52}}


def test_main_excludes_poisoned_old_test_patients_end_to_end(tmp_path, monkeypatch):
    _clinical, _images, records = fixture(n=12)
    for i, record in enumerate(records):
        record.update(baseline_percent=70, baseline_age=60 + i,
                      baseline_sex='Male' if i % 2 else 'Female',
                      baseline_smoking_status='Ex-smoker')
    expected = {r['patient_id'] for r in records[:10]}
    for record in records[10:]:
        for point in record['targets']:
            point['fvc_ml'] = 'OLD_TEST_MUST_NOT_BE_EVALUATED'
    source = tmp_path / 'results/osic_forecast_20261114/cohort.json'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({'records': records, 'patient_split': {
        r['patient_id']: 'test' if i >= 10 else 'train' if i < 8 else 'validation'
        for i, r in enumerate(records)}}))
    cfg = {**configuration(), 'outer_folds': 2, 'inner_folds': 2,
           'encoders': [], 'bootstrap_resamples': 20, 'claim_boundary': 'synthetic test'}
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg))

    def synthetic_bank(_config, ids):
        assert set(ids) == expected
        return {'clinical': None}, {}

    monkeypatch.setattr(benchmark, 'ROOT', tmp_path)
    monkeypatch.setattr(benchmark, 'load_banks', synthetic_bank)
    destination = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', ['benchmark_encoders.py', '--config', str(config),
                                     '--output', str(destination), '--jobs', '1'])
    benchmark.main()
    summary = json.loads((destination / 'summary.json').read_text())
    folds = json.loads((destination / 'folds.json').read_text())
    assert summary['development_patients'] == 10
    assert summary['old_test_evaluated'] is False
    assert set(folds['patient_ids']) == expected
    import pandas as pd
    assert set(pd.read_csv(destination / 'static_oof_predictions.csv').patient_id) == expected
    assert set(pd.read_csv(destination / 'sequential_oof_predictions.csv').patient_id) == expected
