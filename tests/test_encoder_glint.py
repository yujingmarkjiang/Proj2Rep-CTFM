"""CPU checks of native-grid pooling, provenance and frozen-state auditing."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import encoder_glint


def test_global_and_depth_thirds_follow_native_flattening_order():
    tokens = torch.arange(54, dtype=torch.float32).reshape(27, 2)
    global_vector, vector = encoder_glint.pool_tokens(tokens, grid=(3, 3, 3))
    torch.testing.assert_close(global_vector, tokens.mean(0))
    expected = torch.cat([tokens.mean(0), tokens[:9].mean(0),
                          tokens[9:18].mean(0), tokens[18:].mean(0)])
    torch.testing.assert_close(vector, expected)
    assert vector.shape == (8,)


def test_pooling_rejects_wrong_grid_and_nonfinite_values():
    with pytest.raises(ValueError, match='grid'):
        encoder_glint.pool_tokens(torch.zeros(26, 2), grid=(3, 3, 3))
    bad = torch.zeros(27, 2)
    bad[0, 0] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        encoder_glint.pool_tokens(bad, grid=(3, 3, 3))


def test_state_digest_detects_weights_and_nonpersistent_buffers():
    model = torch.nn.Linear(2, 3).eval().requires_grad_(False)
    model.register_buffer('runtime_buffer', torch.arange(3), persistent=False)
    before = encoder_glint.frozen_state_digest(model)
    with torch.inference_mode():
        model(torch.zeros(1, 2))
    assert encoder_glint.frozen_state_digest(model) == before
    model.runtime_buffer[0] += 1
    assert encoder_glint.frozen_state_digest(model) != before
    changed_buffer = encoder_glint.frozen_state_digest(model)
    with torch.no_grad():
        model.weight[0, 0] += 1
    assert encoder_glint.frozen_state_digest(model) != changed_buffer


def test_native_manifest_rejects_duplicate_or_unsafe_patients():
    row = {'patient_id': 'patient-1', 'nifti_sha256': 'a' * 64, 'nifti_path': 'volume.nii'}
    with pytest.raises(ValueError, match='Duplicate'):
        encoder_glint.validate_records({'records': [row, row]})
    with pytest.raises(ValueError, match='Unsafe'):
        encoder_glint.validate_records({'records': [{**row, 'patient_id': '../escape'}]})


def test_source_hash_checked_before_preprocessing(tmp_path, monkeypatch):
    monkeypatch.setattr(encoder_glint, 'ROOT', tmp_path)
    source = tmp_path / 'source.nii'
    source.write_bytes(b'changed-native-ct')
    row = {'patient_id': 'patient-1', 'nifti_path': str(source), 'nifti_sha256': 'a' * 64}
    called = []
    with pytest.raises(ValueError, match='hash mismatch'):
        encoder_glint.prepare_volume(row, lambda value: called.append(value))
    assert not called
    assert hashlib.sha256(source.read_bytes()).hexdigest() != row['nifti_sha256']
