"""Native tiling geometry and overlap conservation for the frozen CT encoder."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from encoder_nnfoundation import axis_starts, prepare_hu_volume, tile_pooling_weights


@pytest.mark.parametrize("length", [192, 193, 256, 384, 385, 512, 1001])
def test_native_axis_tiles_cover_every_voxel_without_resizing(length):
    starts = axis_starts(length)
    covered = np.zeros(length, dtype=int)
    for start in starts:
        assert 0 <= start <= length - 192
        covered[start : start + 192] += 1
    assert (covered > 0).all()
    assert starts[0] == 0 and starts[-1] == length - 192


@pytest.mark.parametrize("length", [0, 191, 192.0, -1])
def test_unpadded_or_noninteger_axis_rejected(length):
    with pytest.raises(ValueError, match="already be padded"):
        axis_starts(length)


def test_padding_is_after_native_zscore_and_overlap_weights_conserve_original_voxels(
    tmp_path,
):
    hu = np.arange(41 * 57 * 73, dtype=np.float32).reshape(41, 57, 73) % 1800 - 1000
    path = tmp_path / "physical_hu.nii"
    affine = np.diag([0.7, 0.8, 2.3, 1.0])
    nib.save(nib.Nifti1Image(hu, affine), path)
    pixels, inverse, info = prepare_hu_volume(path)
    assert pixels.shape == (192, 192, 192)
    assert sorted(info["native_zyx_shape"]) == sorted(hu.shape)
    assert info["mean_hu"] == pytest.approx(float(hu.mean(dtype=np.float64)))
    assert info["std_hu"] == pytest.approx(float(hu.std(dtype=np.float64)))
    assert info["resampling"] is False
    assert info["all_source_voxels_covered"]
    assert sorted(info["spacing_zyx_mm"]) == pytest.approx([0.7, 0.8, 2.3])
    valid = inverse > 0
    assert valid.sum() == hu.size
    assert (pixels[~valid] == 0).all()
    assert pixels[valid].mean() == pytest.approx(0, abs=2e-7)
    assert pixels[valid].std() == pytest.approx(1, abs=2e-7)
    weights = tile_pooling_weights(
        inverse, (0, 0, 0), info["native_zyx_shape"], info["padding_before_zyx"]
    )
    assert weights.shape == (9, 13824)
    assert weights[0].sum() == pytest.approx(hu.size / 512, rel=2e-7)
    np.testing.assert_allclose(weights[1:].sum(0), weights[0], rtol=0, atol=0)
    assert (weights[1:].sum(1) > 0).all()


def test_inverse_overlap_conserves_voxels_across_multiple_native_tiles():
    shape = (192, 200, 208)
    starts = list(itertools.product(*(axis_starts(n) for n in shape)))
    coverage = np.zeros(shape, dtype=np.uint8)
    for z, y, x in starts:
        coverage[z : z + 192, y : y + 192, x : x + 192] += 1
    inverse = 1 / coverage.astype(np.float32)
    sums = np.zeros(9)
    for start in starts:
        weights = tile_pooling_weights(inverse, start, shape, (0, 0, 0))
        sums += weights.sum(1)
    assert sums[0] == pytest.approx(np.prod(shape) / 512, rel=1e-7)
    assert sums[1:].sum() == pytest.approx(sums[0], rel=1e-7)


@pytest.mark.parametrize("invalid", ["constant", "nonfinite"])
def test_invalid_native_intensity_inputs_rejected_before_model(tmp_path, invalid):
    values = np.ones((16, 17, 18), dtype=np.float32)
    if invalid == "nonfinite":
        values[0, 0, 0] = np.nan
    path = tmp_path / "invalid.nii"
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)
    with pytest.raises(ValueError):
        prepare_hu_volume(path)
