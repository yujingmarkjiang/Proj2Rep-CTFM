"""Regression tests for patient-separated pretraining and transferable waveform inputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from embed_spiro import summarize
from predict_spiro_encoder import raw_inputs
from prepare_spiro_pretraining import waveform
from spiro_encoder import SpirometryEncoder
from train_spiro_encoder import batches
from spiro_transfer_model import BASE_COLUMNS, EMBED, matrix


def test_balanced_pairs_never_cross_patient_or_holdout():
    counts = np.array([2, 4, 1, 2, 5, 3, 6, 1, 4])
    starts = np.r_[0, counts.cumsum()[:-1]]
    ids = np.repeat(np.arange(len(counts)), counts)
    eligible = np.array([0, 1, 3, 4, 5, 6, 8])
    all_people = []
    for rank in (0, 1):
        for ix in batches(eligible, starts, counts, 3, 2, rank, 2):
            a, b = np.split(ix, 2)
            np.testing.assert_array_equal(ids[a], ids[b])
            assert (a != b).all()
            all_people.extend(ids[a])
    np.testing.assert_array_equal(sorted(all_people), eligible)


def test_waveform_axes_and_reversal():
    d = np.r_[np.zeros(25), np.arange(35), np.linspace(35, 0, 220), np.full(50, -10)]
    a, fa = waveform(d, 1.0)
    b, _ = waveform(d, 1.1)
    assert a.shape == (3, 128)
    np.testing.assert_allclose(b, 1.1 * a, rtol=2e-5, atol=1e-6)
    assert (np.diff(a[1]) >= 0).all()
    assert fa[-1] > 0
    assert waveform(np.zeros(120), 1.1) is None
    assert summarize(np.ones((1, 192)), fa[None]).shape == (210,)


def test_post_bd_input_refused_before_encoding():
    raw = {"patient_id": "test", "maneuvers": [{"SPATTYPE": "Bron"}]}
    with pytest.raises(ValueError, match="pre-bronchodilator"):
        raw_inputs(raw, "cpu")


def test_encoder_gradient_and_unmasked_embedding():
    torch.manual_seed(5)
    m = SpirometryEncoder(width=32, depth=1, heads=4)
    x = torch.randn(8, 3, 128)
    mask = torch.rand(8, 32) < 0.4
    rec, con, _ = m(x, mask)
    (rec + con).backward()
    assert torch.isfinite(m.input.weight.grad).all()
    torch.testing.assert_close(m.embed(x[:1]), m.embed(x)[:1], rtol=1e-4, atol=1e-5)


def test_fold_transforms_ignore_query_targets_and_other_query_rows():
    rng = np.random.default_rng(10)
    f = pd.DataFrame(
        rng.normal(size=(24, len(BASE_COLUMNS + EMBED))), columns=BASE_COLUMNS + EMBED
    )
    query = f.iloc[-3:].copy()
    _, a = matrix(f.iloc[:-3], query, True)
    query["post_ratio"] = 999
    query.iloc[1, :] = 300
    _, b = matrix(f.iloc[:-3], query, True)
    np.testing.assert_allclose(a[0], b[0])
