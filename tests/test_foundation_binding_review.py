"""Automatic text embeddings must match the selected model's frozen bank."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import predict_lung_research as cli


def bound_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    source = tmp_path / "foundation_manifest.json"
    payload = {
        "revision": "original-pinned",
        "features_dim": 4096,
        "modality": "baseline_clinical_text",
    }
    source.write_text(json.dumps(payload))
    metadata = {
        "source_receipts": {
            "qwen_base_clinical": {
                "manifest_path": source.name,
                "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        },
        "encoder_revisions": {"qwen_base_clinical": "original-pinned"},
        "feature_dimensions": {"qwen_base_clinical": 4096},
    }
    return source, payload, metadata


def test_exact_bound_text_manifest_is_accepted_before_encoder_loading(
    tmp_path, monkeypatch
):
    source, _, metadata = bound_manifest(tmp_path, monkeypatch)
    assert cli.bound_text_manifest(metadata) == source


@pytest.mark.parametrize(
    "change",
    [
        {"revision": "different-checkpoint"},
        {"features_dim": 8192},
        {"modality": "image"},
    ],
)
def test_bound_text_revision_dimension_and_modality_rejected(
    tmp_path, monkeypatch, change
):
    source, payload, metadata = bound_manifest(tmp_path, monkeypatch)
    payload.update(change)
    source.write_text(json.dumps(payload))
    
    
    metadata["source_receipts"]["qwen_base_clinical"]["manifest_sha256"] = (
        hashlib.sha256(source.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="revision|dimension"):
        cli.bound_text_manifest(metadata)


def test_bound_manifest_byte_change_rejected_before_encoder_loading(
    tmp_path, monkeypatch
):
    source, payload, metadata = bound_manifest(tmp_path, monkeypatch)
    payload["new_pooling_recipe"] = "different feature order"
    source.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="manifest disagrees"):
        cli.bound_text_manifest(metadata)


def test_nonstandard_dimension_rejected_even_when_metadata_agrees(
    tmp_path, monkeypatch
):
    source, payload, metadata = bound_manifest(tmp_path, monkeypatch)
    payload["features_dim"] = 8192
    source.write_text(json.dumps(payload))
    metadata["feature_dimensions"]["qwen_base_clinical"] = 8192
    metadata["source_receipts"]["qwen_base_clinical"]["manifest_sha256"] = (
        hashlib.sha256(source.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="dimension"):
        cli.bound_text_manifest(metadata)
