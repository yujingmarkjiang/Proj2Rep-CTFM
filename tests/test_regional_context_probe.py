import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from regional_context_probe import design, metric_samples


def test_paired_bootstrap_metrics_match_sklearn_with_ties_and_repeated_patients():
    labels = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    scores = np.array([0.3, 0.3, 0.1, 0.5, 0.8, 0.8, 0.5, 0.2])
    ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    weights = np.array([[1, 2, 0, 1], [1, 1, 1, 1]])
    results = metric_samples(labels, scores, ids, weights)
    for result, w in zip(results, weights, strict=True):
        expected = [metric(labels, scores, sample_weight=w[ids]) for metric in (roc_auc_score, average_precision_score)]
        np.testing.assert_allclose(result, expected)


def test_axial_context_uses_neighbors_within_scan_and_restores_input_order():
    regions = np.random.default_rng(42).normal(size=(5, 16, 7)).astype(np.float32)
    order = np.array([3, 1, 0, 4, 2])
    pos = np.arange(5) / 4
    center = np.zeros(7)
    basis = np.eye(7)[:, :4]
    expected = design(regions, pos, center, basis)
    np.testing.assert_allclose(expected[order], design(regions[order], pos[order], center, basis))
    np.testing.assert_allclose(expected[0, :, 4:8], regions[0, :, :4] - regions[1, :, :4], atol=1e-6)
    np.testing.assert_allclose(design(regions[:1], pos[:1], center, basis)[..., 4:12], 0)
