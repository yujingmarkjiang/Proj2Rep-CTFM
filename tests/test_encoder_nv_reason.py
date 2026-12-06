"""CPU checks for fixed vision-token pooling and immutable feature provenance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from encoder_nv_reason import frozen_state_digest, pool_grid_features, validate_records


def test_global_and_regional_pooling_preserves_spatial_order():
    grid = torch.zeros(4, 4, 4, 2)
    expected = []
    for z in range(2):
        for y in range(2):
            for x in range(2):
                value = 100 * z + 10 * y + x
                grid[z * 2 : (z + 1) * 2, y * 2 : (y + 1) * 2, x * 2 : (x + 1) * 2] = (
                    torch.tensor([value, value + 1])
                )
                expected.extend([value, value + 1])
    global_features, pooled = pool_grid_features(grid.reshape(-1, 2), (4, 4, 4))
    assert global_features.tolist() == pytest.approx([55.5, 56.5])
    assert pooled.tolist() == pytest.approx([55.5, 56.5] + expected)
    assert pooled.shape == (18,)


def test_pooling_promotes_bfloat16_to_float32_and_accepts_single_batch():
    tokens = torch.arange(64 * 3).reshape(1, 64, 3).to(torch.bfloat16)
    global_features, pooled = pool_grid_features(tokens, (4, 4, 4))
    assert pooled.dtype == torch.float32 and global_features.dtype == torch.float32
    assert np.isfinite(pooled.numpy()).all()


@pytest.mark.parametrize(
    "tokens,grid",
    [
        (torch.ones(63, 2), (4, 4, 4)),
        (torch.ones(8, 2), (1, 2, 4)),
        (torch.full((8, 2), float("nan")), (2, 2, 2)),
    ],
)
def test_invalid_visual_grid_or_nonfinite_tokens_rejected(tokens, grid):
    with pytest.raises(ValueError):
        pool_grid_features(tokens, grid)


def test_frozen_checksum_detects_nonpersistent_buffer_or_weight_mutation():
    module = torch.nn.Linear(2, 3)
    module.register_buffer("rotary", torch.ones(4), persistent=False)
    before = frozen_state_digest(module)
    module.rotary.add_(1)
    assert frozen_state_digest(module) != before
    module.rotary.sub_(1)
    assert frozen_state_digest(module) == before
    with torch.no_grad():
        module.weight[0, 0].add_(1)
    assert frozen_state_digest(module) != before


def test_input_manifest_rejects_duplicate_or_unsafe_patient_and_missing_hash():
    row = {
        "patient_id": "ID001",
        "nifti_path": "data/native/a.nii.gz",
        "nifti_sha256": "a" * 64,
    }
    assert validate_records({"records": [row]}) == [row]
    for bad in (
        {"records": [row, row]},
        {"records": [{**row, "patient_id": "../escape"}]},
        {"records": [{**row, "nifti_sha256": "invalid"}]},
    ):
        with pytest.raises(ValueError):
            validate_records(bad)
