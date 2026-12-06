"""Native DALE HU preprocessing, orientation, pooling and frozen-state guards."""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from encoder_dale import (
    aggregate,
    load_slices,
    native_transform,
    slice_indices,
    state_hash,
)


def test_hu_transform_matches_card_without_imagenet_or_double_scaling():
    hu = np.asarray([[[-2000, -997, -142.39, 888, 3000]]], dtype=np.float32)
    image = np.tile(hu, (1, 512, 103))[:, :, :512]
    actual = native_transform(image, "dale_ct_0").numpy()[:, 0]
    clipped = np.clip(image, -997, 888)
    unit = (clipped + 997) / (888 + 997)
    mean = (-142.39 + 997) / (888 + 997)
    std = 360.97 / (888 + 997)
    np.testing.assert_allclose(actual, (unit - mean) / std, atol=5e-7)


def test_exact_legacy_1s_patch_alignment_uses_nearest_504():
    image = np.linspace(-900, 800, 512 * 512, dtype=np.float32).reshape(1, 512, 512)
    transformed = native_transform(image, "dale_ct_1s")
    assert transformed.shape == (1, 1, 504, 504)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy((image + 142.39) / 360.97)[:, None],
        size=(504, 504),
        mode="nearest",
    )
    torch.testing.assert_close(transformed, expected)


def test_sampling_uses_unique_prespecified_indices_without_repeating_thin_volumes():
    assert len(slice_indices(20)) == 20
    indices = slice_indices(100)
    assert len(indices) == 32 and indices[0] == 0 and indices[-1] == 99
    assert np.all(np.diff(indices) > 0)


def test_lps_orientation_and_physical_inferior_to_superior_order(tmp_path):
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6).astype(np.float32)
    affine = np.diag([1, 1, -2, 1]).astype(float)
    path = tmp_path / "native.nii"
    nib.save(nib.Nifti1Image(data, affine), path)
    slices, geometry = load_slices(path, count=6)
    expected = data[::-1, ::-1, ::-1]
    np.testing.assert_array_equal(slices[0], expected[:, :, 0].T)
    np.testing.assert_array_equal(slices[-1], expected[:, :, -1].T)
    assert np.all(np.diff(geometry["selected_superior_mm"]) > 0)


def test_pooling_preserves_global_and_relative_depth_layout():
    features = np.arange(6 * 2).reshape(6, 2).astype(np.float32)
    global_features, regional = aggregate(features)
    assert global_features.shape == (4,) and regional.shape == (10,)
    np.testing.assert_allclose(global_features[:2], features.mean(0))
    np.testing.assert_allclose(global_features[2:], features.std(0, ddof=0))
    np.testing.assert_allclose(regional[4:6], features[:2].mean(0))
    np.testing.assert_allclose(regional[-2:], features[-2:].mean(0))


def test_state_hash_detects_buffer_or_weight_mutation_and_frozen_eval_is_stable():
    model = (
        nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)).requires_grad_(False).eval()
    )
    original = state_hash(model)
    with torch.inference_mode():
        model(torch.randn(2, 3))
    assert state_hash(model) == original
    model[1].running_mean[0] += 1
    assert state_hash(model) != original


def test_nonfinite_or_empty_features_are_rejected():
    with pytest.raises(ValueError):
        aggregate(np.zeros((1, 1024), np.float32))
    with pytest.raises(ValueError):
        native_transform(np.full((2, 32, 32), np.nan, np.float32), "dale_ct_0")
