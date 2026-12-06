"""Test that no withheld samples leak into model inputs or interpolation controls."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_encoder import ProjectionEncoder, bare_input, masked_inputs


@pytest.mark.parametrize("size", [(6, 16), (12, 40)])
def test_no_target_leakage_and_native_bounds(size):
    g = torch.Generator().manual_seed(29)
    x = torch.randn(2, 64, 128)
    rows = torch.tensor([32, 64])
    cols = torch.tensor([110, 128])
    a, mask, v, h = masked_inputs(x, rows, cols, g, size)
    altered = x.clone()
    altered[mask] = 10000.0
    b, mask2, v2, h2 = masked_inputs(altered, rows, cols, g.manual_seed(29), size)
    assert torch.equal(a, b) and torch.equal(mask, mask2)
    assert torch.equal(v[mask], v2[mask]) and torch.equal(h[mask], h2[mask])
    assert not mask[0, 32:, :].any() and not mask[0, :, 110:].any()
    assert mask.sum() > 0


def test_linear_ramp_interpolation_and_embedding_shape():
    x = (torch.arange(64)[:, None] + torch.arange(128)[None, :]).float()[None]
    r, c = torch.tensor([64]), torch.tensor([128])
    inp, mask, v, h = masked_inputs(x, r, c, torch.Generator().manual_seed(6), (8, 24))
    torch.testing.assert_close(v[mask], x[mask])
    torch.testing.assert_close(h[mask], x[mask])
    bare = bare_input(x, r, c)
    assert torch.equal(bare[:, 0], x) and not bare[:, 2].any()
    m = ProjectionEncoder().eval()
    y, z, a = m(inp)
    assert y.shape == x.shape and z.shape == (1, 128) and a.shape == (1, 2)


def test_expanded_sampler_uses_all_views_at_epoch_boundary():
    from itertools import islice
    import numpy as np
    from train_expanded_projections import batches

    draws = np.concatenate(list(islice(batches(13, 8), 4)))
    assert sorted(draws[:13].tolist()) == list(range(13))
    assert sorted(draws[13:26].tolist()) == list(range(13))
