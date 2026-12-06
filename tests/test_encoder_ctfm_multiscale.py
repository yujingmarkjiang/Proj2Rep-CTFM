"""Fixed CT-FM multiscale pooling and physical-affine preprocessing checks."""

from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import encoder_ctfm_multiscale as encoder


def test_tile_pooling_has_fixed_mean_std_and_corner_order():
    global_features = np.full(512, -1.0)
    tiles = np.repeat(np.arange(27)[:, None], 512, axis=1)
    pooled = encoder.pool_tile_features(global_features, tiles)
    assert pooled.shape == (5632,)
    assert np.all(pooled[:512] == -1)
    assert np.all(pooled[512:1024] == 13)
    assert pooled[1024] == pytest.approx(np.std(np.arange(27)))
    assert encoder.CORNER_INDICES == [0, 2, 6, 8, 18, 20, 24, 26]
    assert pooled[1536:].reshape(8, 512)[:, 0].tolist() == encoder.CORNER_INDICES


def test_nonfinite_or_wrong_tile_counts_are_rejected():
    with pytest.raises(ValueError):
        encoder.pool_tile_features(np.zeros(512), np.zeros((26, 512)))
    values = np.zeros((27, 512))
    values[3, 8] = np.nan
    with pytest.raises(ValueError):
        encoder.pool_tile_features(np.zeros(512), values)


def test_native_ras_affine_is_converted_to_lps_before_physical_resampling(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(encoder, "ROOT", tmp_path)
    source = tmp_path / "native.nii"
    ras = np.diag([-2.0, -3.0, 4.0, 1.0])
    nib.save(nib.Nifti1Image(np.full((3, 4, 5), -500, dtype=np.int16), ras), source)
    captured = {}

    def resample(volume, affine, size):
        captured.update(affine=affine, size=size, finite=np.isfinite(volume).all())
        return np.full((128, 128, 128), 0.5, dtype=np.float16), {
            "target_orientation": "SPL"
        }

    monkeypatch.setattr(encoder, "resample_spl", resample)
    cube, receipt = encoder.prepare_case(
        {
            "patient_id": "case",
            "nifti_path": str(source),
            "nifti_sha256": encoder.digest(source),
        }
    )
    np.testing.assert_array_equal(captured["affine"], np.diag([2.0, 3.0, 4.0, 1.0]))
    assert captured["size"] == 128 and captured["finite"]
    assert cube.shape == (128, 128, 128) and receipt["patient_id"] == "case"
