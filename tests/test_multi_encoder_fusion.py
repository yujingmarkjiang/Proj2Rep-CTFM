"""Outcome isolation, matched arms, missing images and portable inference."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_multi_encoder_fusion import read_records

from lungct.multi_encoder_fusion import (
    ARMS,
    BANK_ORDER,
    FrozenFeatureTransforms,
    MultiEncoderFusionHead,
    MultiEncoderFusionPredictor,
    clinical_features,
    nodal_basis,
    save_fusion_checkpoint,
)


@pytest.fixture
def sample():
    rng = np.random.default_rng(73)
    records = [
        {
            "patient_id": f"p{i}",
            "task": "fibrosis",
            "baseline_fvc_ml": 2000 + 100 * i,
            "baseline_percent": 55 + i,
            "baseline_age": 60 + i,
            "baseline_sex": "Male" if i % 2 else "Female",
            "baseline_smoking_status": "Ex-smoker",
            "baseline_week": -2,
            "landmark_week": 0,
            "features_path": None,
            "targets": [{"week": 24, "elapsed_years": 0.5, "fvc_ml": 1800}],
        }
        for i in range(12)
    ]
    qwen = rng.normal(size=(12, 15))
    banks = {bank: rng.normal(size=(12, 14 + i)) for i, bank in enumerate(BANK_ORDER)}
    transforms = FrozenFeatureTransforms.fit(records, qwen, banks, components=3)
    torch.manual_seed(17)
    head = MultiEncoderFusionHead(transforms.input_dimension, 8)
    
    with torch.no_grad():
        head.layers[-1].weight.normal_(0, 0.05)
    config = {
        "active_banks": ARMS["nv_glint"],
        "hidden": 8,
        "max_correction_liters": 2,
        "knots": [0.25, 0.5, 0.75, 1.0],
    }
    return records, qwen, banks, transforms, head, config


def test_baseline_anchor_and_nodal_interpolation():
    basis = nodal_basis([0, 0.125, 0.25, 0.375, 1, 2])
    np.testing.assert_array_equal(basis[0], 0)
    np.testing.assert_allclose(basis[1], [0.5, 0, 0, 0])
    np.testing.assert_allclose(basis[3], [0.5, 0.5, 0, 0])
    np.testing.assert_array_equal(basis[-1], [0, 0, 0, 1])


@pytest.mark.parametrize(
    "knots", [[], [float("nan")], [float("inf")], [0], [0.5, 0.5], [1, 0.5]]
)
def test_invalid_temporal_basis(knots):
    with pytest.raises(ValueError):
        nodal_basis([0.5], knots)


def test_labels_identifiers_prompt_and_paths_do_not_change_decisions(sample):
    records, qwen, banks, transforms, head, config = sample
    predictor = MultiEncoderFusionPredictor(head, transforms, config)
    original = predictor.predict(records, banks, qwen, np.zeros(12), [0, 0.5, 1])
    poisoned = copy.deepcopy(records)
    for row in poisoned:
        row.update(
            patient_id="poison",
            prompt="Future death and disease label",
            targets=object(),
            label=float("nan"),
            split="test",
            features_path="/unreadable/forbidden/path",
            nifti_path="metadata must not be a feature",
        )
    changed = predictor.predict(poisoned, banks, qwen, np.zeros(12), [0, 0.5, 1])
    np.testing.assert_array_equal(original["fvc_ml"], changed["fvc_ml"])
    np.testing.assert_array_equal(
        original["fvc_ml"][:, 0], [r["baseline_fvc_ml"] for r in records]
    )


def test_disallowed_banks_are_ignored_by_each_arm(sample):
    records, qwen, banks, transforms, _, _ = sample
    for active in ARMS.values():
        reference, _ = transforms.transform(records, qwen, banks, active)
        poisoned = {
            bank: values.copy() if bank in active else object()
            for bank, values in banks.items()
        }
        actual, _ = transforms.transform(records, qwen, poisoned, active)
        np.testing.assert_array_equal(reference, actual)


def test_all_missing_is_finite_with_explicit_masks_and_no_id_lookup(sample):
    records, qwen, banks, transforms, head, config = sample
    predictor = MultiEncoderFusionPredictor(head, transforms, config)
    missing = predictor.predict(records, {}, qwen, np.zeros(12), [0, 0.25, 1])
    assert not missing["availability_mask"].any()
    assert np.isfinite(missing["fvc_ml"]).all()
    masks = {bank: np.full_like(values, np.nan) for bank, values in banks.items()}
    explicit_nan = predictor.predict(records, masks, qwen, np.zeros(12), [0, 0.25, 1])
    np.testing.assert_array_equal(missing["fvc_ml"], explicit_nan["fvc_ml"])
    assert np.max(np.abs(missing["nodal_deviations_liters"])) <= 2


def test_partial_nonfinite_available_bank_rejected(sample):
    records, qwen, banks, transforms, _, _ = sample
    banks["glint"][0, 0] = np.nan
    with pytest.raises(ValueError, match="whole-row"):
        transforms.transform(records, qwen, banks, ARMS["nv_glint"])


def test_projection_state_is_training_only_and_runtime_frozen(sample):
    records, qwen, banks, transforms, _, _ = sample
    np.testing.assert_allclose(
        transforms.projections["glint"]["mean"], banks["glint"].mean(0)
    )
    original = transforms.projections["qwen"]["mean"].copy()
    transforms.transform(
        records, qwen * 1000, {k: v * 1000 for k, v in banks.items()}, BANK_ORDER
    )
    np.testing.assert_array_equal(original, transforms.projections["qwen"]["mean"])
    assert int(transforms.projections["qwen"]["training_rows"]) == 12


def test_save_load_forecast_parity(sample, tmp_path):
    records, qwen, banks, transforms, head, config = sample
    before = MultiEncoderFusionPredictor(head, transforms, config).predict(
        records, banks, qwen, np.full(12, -0.2), [0, 0.5, 1.5]
    )
    save_fusion_checkpoint(tmp_path, head, transforms, config)
    after = MultiEncoderFusionPredictor.load(tmp_path).predict(
        records, banks, qwen, np.full(12, -0.2), [0, 0.5, 1.5]
    )
    np.testing.assert_array_equal(before["fvc_ml"], after["fvc_ml"])
    np.testing.assert_array_equal(
        before["availability_mask"], after["availability_mask"]
    )


@pytest.mark.parametrize("bound", [0, -1, float("nan"), float("inf")])
def test_invalid_head_bound(bound):
    with pytest.raises(ValueError):
        MultiEncoderFusionHead(max_correction_liters=bound)


def test_invalid_baseline_and_forbidden_manifest_role(sample, tmp_path):
    records = sample[0]
    broken = copy.deepcopy(records)
    broken[0]["baseline_fvc_ml"] = 0
    with pytest.raises(ValueError):
        clinical_features(broken)
    with pytest.raises(ValueError, match="Only original"):
        read_records(tmp_path / "never_opened", "test", 12)
