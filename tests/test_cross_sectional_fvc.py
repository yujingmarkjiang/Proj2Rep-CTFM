"""Leakage, patient-fold and train-only preprocessing guards for the diagnostic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cross_sectional_fvc import (
    checked_outer_folds,
    clinical_without_fvc,
    transform_fold,
)


def test_target_percent_and_future_values_cannot_enter_clinical_predictors():
    record = {
        "baseline_age": 65,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "baseline_week": -4,
        "landmark_week": 0,
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "targets": [{"week": 52, "fvc_ml": 1000}],
    }
    original = clinical_without_fvc(record)

    class Poison:
        def __float__(self):
            raise AssertionError("Forbidden PFT field was read")

    changed = {
        **record,
        "baseline_fvc_ml": Poison(),
        "baseline_percent": Poison(),
        "targets": Poison(),
    }
    np.testing.assert_array_equal(clinical_without_fvc(changed), original)
    assert original.shape == (7,)


def test_old_test_or_overlapping_fold_patients_are_rejected():
    ids = ["a", "b", "c", "d"]
    stored = {
        "patient_ids": ids,
        "outer_validation": {"0": ["a", "b"], "1": ["c", "d"]},
    }
    assert len(checked_outer_folds(ids, stored, {"old-test"})) == 2
    with pytest.raises(ValueError, match="old-test"):
        checked_outer_folds(ids, stored, {"b"})
    changed = {**stored, "outer_validation": {"0": ["a", "b"], "1": ["b", "c", "d"]}}
    with pytest.raises(ValueError, match="overlapping"):
        checked_outer_folds(ids, changed, set())


def test_scaling_and_pca_never_fit_outer_or_inner_held_patients():
    clinical = np.asarray([[0, 1], [1, 3], [3, 6], [7, 5], [1000, -1000]], float)
    images = np.asarray(
        [[0, 1, 2], [1, 4, 2], [3, 5, 8], [9, 3, 7], [5000, 9000, -1000]], float
    )
    train, held = np.asarray([0, 1, 2, 3]), np.asarray([4])
    fit, _predict, receipt = transform_fold(clinical, images, train, held, 17)
    np.testing.assert_allclose(
        receipt["clinical_scaler"].mean_, clinical[train].mean(0)
    )
    np.testing.assert_allclose(receipt["image_scaler"].mean_, images[train].mean(0))
    cchanged, ichanged = clinical.copy(), images.copy()
    cchanged[held] *= -1000
    ichanged[held] *= -1000
    repeat, _future, second = transform_fold(cchanged, ichanged, train, held, 17)
    np.testing.assert_allclose(repeat, fit)
    np.testing.assert_allclose(second["pca"].components_, receipt["pca"].components_)


def test_missing_fold_coverage_rejected():
    ids = ["a", "b", "c"]
    with pytest.raises(ValueError, match="cover"):
        checked_outer_folds(
            ids,
            {"patient_ids": ids, "outer_validation": {"0": ["a"], "1": ["b"]}},
            set(),
        )
