"""CPU checks of fixed RadFinder feature selection and source validation."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import encoder_radfinder


def test_retrieval_and_disease_embeddings_are_preserved_in_concat():
    retrieval = torch.arange(512, dtype=torch.float32).unsqueeze(0)
    disease = -retrieval
    first, second, combined = encoder_radfinder.combine_features(retrieval, disease)
    assert first.shape == second.shape == (512,)
    assert combined.shape == (1024,)
    torch.testing.assert_close(combined[:512], first)
    torch.testing.assert_close(combined[512:], second)


@pytest.mark.parametrize('shape', [(2, 512), (1, 511), (512,)])
def test_wrong_native_embedding_shape_rejected(shape):
    with pytest.raises(ValueError, match='Expected'):
        encoder_radfinder.combine_features(torch.zeros(shape), torch.zeros(1, 512))


def test_missing_disease_or_nonfinite_embedding_rejected():
    with pytest.raises(ValueError, match='Expected'):
        encoder_radfinder.combine_features(torch.zeros(1, 512), None)
    bad = torch.zeros(1, 512)
    bad[0, 2] = torch.inf
    with pytest.raises(ValueError, match='Nonfinite'):
        encoder_radfinder.combine_features(torch.zeros(1, 512), bad)


def test_native_hash_checked_before_shared_processor(tmp_path, monkeypatch):
    monkeypatch.setattr(encoder_radfinder, 'ROOT', tmp_path)
    path = tmp_path / 'source.nii'
    path.write_bytes(b'native-ct')
    called = []
    row = {'patient_id': 'patient-1', 'nifti_path': str(path), 'nifti_sha256': 'b' * 64}
    with pytest.raises(ValueError, match='hash mismatch'):
        encoder_radfinder.prepare_volume(row, lambda value: called.append(value))
    assert not called
