"""Regression checks for the scan boundaries and exact tied-score bootstrap."""

import numpy as np
from model import scan_features
from report import metric_draws
from sklearn.metrics import average_precision_score, roc_auc_score


def test_contrasts_and_scan_order():
    rng = np.random.default_rng(42)
    regions = rng.normal(size=(4, 64, 512)).astype(np.float32)
    projection = rng.normal(size=(512, 32)).astype(np.float32)
    offset = rng.normal(size=32).astype(np.float32)
    z = np.array([1.0, 2.0, 3.0, 5.0])
    x = scan_features(regions, z, projection, offset).reshape(4, 8, 8, 66)
    centre = x[1, 2, 2, :16]
    neighbours = (
        x[1, 1, 2, :16] + x[1, 3, 2, :16] + x[1, 2, 1, :16] + x[1, 2, 3, :16]
    ) / 4
    np.testing.assert_allclose(x[1, 2, 2, 32:48], centre - neighbours, atol=2e-5)
    corner_neighbours = (x[0, 1, 0, :16] + x[0, 0, 1, :16]) / 2
    np.testing.assert_allclose(
        x[0, 0, 0, 32:48], x[0, 0, 0, :16] - corner_neighbours, atol=2e-5
    )
    np.testing.assert_allclose(
        x[0, 0, 2, 48:64], x[0, 0, 2, :16] - x[1, 0, 2, :16], atol=2e-5
    )
    order = [3, 1, 2, 0]
    permuted = scan_features(regions[order], z[order], projection, offset)
    np.testing.assert_allclose(permuted, x[order].reshape(-1, 66), atol=1e-5)
    single = scan_features(regions[:1], z[:1], projection, offset)
    np.testing.assert_array_equal(single[:, 48:64], 0)


def test_tied_bootstrap_matches_reweighted_sklearn():
    rng = np.random.default_rng(42)
    patients = np.repeat(np.arange(12), 8)
    scores = np.round(rng.random(96), 1)
    labels = rng.random(96) > 0.7
    weights = rng.multinomial(12, [1 / 12] * 12, 45)
    for values, w in zip(
        metric_draws(labels, scores, patients, weights), weights, strict=True
    ):
        expected = [
            average_precision_score(labels, scores, sample_weight=w[patients]),
            roc_auc_score(labels, scores, sample_weight=w[patients]),
        ]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)
