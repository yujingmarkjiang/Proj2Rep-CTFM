"""Versioned numerical protocol guards and preservation of archived v1 code."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_multi_encoder_fusion_v2 as trainer


@pytest.fixture
def protocol_fixture(tmp_path, monkeypatch):
    def record(patient, split):
        return {
            "patient_id": patient,
            "task": "fibrosis",
            "split": split,
            "baseline_fvc_ml": 2500,
            "baseline_percent": 70,
            "baseline_age": 65,
            "baseline_sex": "Male",
            "baseline_smoking_status": "Ex-smoker",
            "baseline_week": -2,
            "landmark_week": 0,
            "targets": [{"week": 24, "elapsed_years": 0.5, "fvc_ml": 2400}],
        }

    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    for split in ("train", "validation"):
        (tmp_path / f"{split}.jsonl").write_text(
            json.dumps(record(split, split)) + "\n"
        )
    cache = tmp_path / "cache"
    cache.mkdir()
    (tmp_path / "protocol.py").write_text("# immutable fixed B8/T256 protocol\n")
    config = {
        "training_manifest": "train.jsonl",
        "validation_manifest": "validation.jsonl",
        "expected_training_patients": 1,
        "expected_validation_patients": 1,
        "common_cache_dir": "cache",
        "expected_input_protocol": "validated_numeric_types_fixed_b8_t256_v3",
        "input_protocol_source_path": "protocol.py",
    }
    return tmp_path, config


def test_old_variable_length_protocol_rejected(protocol_fixture):
    root, config = protocol_fixture
    (root / "cache/receipt.json").write_text(
        json.dumps({"input_protocol": "validated_numeric_type_preserving_v2"})
    )
    with pytest.raises(ValueError, match="fixed B8/T256"):
        trainer.load_inputs(config)


def test_changed_fixed_layout_source_rejected(protocol_fixture):
    root, config = protocol_fixture
    receipt = {
        "input_protocol": config["expected_input_protocol"],
        "input_protocol_source_sha256": "0" * 64,
    }
    (root / "cache/receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="source changed"):
        trainer.load_inputs(config)


def test_original_training_script_still_matches_v1_receipt():
    audit = json.loads(
        (ROOT / "results/multi_encoder_fusion_v1/artifact_audit.json").read_text()
    )
    relative = "scripts/train_multi_encoder_fusion.py"
    actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    assert actual == audit["source_sha256_at_audit"][relative]
