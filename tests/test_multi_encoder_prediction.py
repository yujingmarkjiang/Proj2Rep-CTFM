"""External encoder joins, array integrity and baseline-only CLI intake."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import predict_multi_encoder_lung as cli

from lungct.multi_encoder_fusion import clinical_features


def write_payload(tmp_path, array=None, patient_id="case-1", bank="nv_reason"):
    array = np.array([0.5, -0.25, 1.0]) if array is None else array
    feature_path = tmp_path / "embedding.npy"
    np.save(feature_path, array)
    spec = {
        "path": feature_path.name,
        "sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
    }
    payload = {"patient_id": patient_id, "encoders": {bank: spec}}
    path = tmp_path / "features.json"
    path.write_text(json.dumps(payload))
    return path, feature_path, payload


def test_relative_path_resolves_against_manifest_and_returns_batched_float32(
    tmp_path, monkeypatch
):
    path, feature_path, payload = write_payload(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    features, receipts = cli.load_image_features(path, "case-1")
    np.testing.assert_array_equal(features["nv_reason"], [[0.5, -0.25, 1.0]])
    assert features["nv_reason"].dtype == np.float32
    assert receipts == {
        "nv_reason": {
            "path": str(feature_path.resolve()),
            "sha256": payload["encoders"]["nv_reason"]["sha256"],
            "encoder_revision": None,
        }
    }


def test_patient_join_mismatch_rejects_before_feature_access(tmp_path):
    path = tmp_path / "features.json"
    path.write_text(json.dumps({"patient_id": "different", "encoders": {}}))
    with pytest.raises(ValueError, match="different patient"):
        cli.load_image_features(path, "case-1")


@pytest.mark.parametrize("banks", [{"unapproved_model": None}, []])
def test_unknown_or_nonmapping_encoder_spec_is_rejected(tmp_path, banks):
    path = tmp_path / "features.json"
    path.write_text(json.dumps({"patient_id": "case-1", "encoders": banks}))
    with pytest.raises(ValueError, match="Unknown image encoder"):
        cli.load_image_features(path, "case-1")


def test_tampered_array_fails_byte_checksum(tmp_path):
    path, feature_path, _ = write_payload(tmp_path)
    np.save(feature_path, np.array([999.0]))
    with pytest.raises(ValueError, match="checksum mismatch"):
        cli.load_image_features(path, "case-1")


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        (None, {"nv_reason": "revision-a"}),
        ("revision-b", {"nv_reason": "revision-a"}),
        ("revision-a", {}),
    ],
)
def test_expected_encoder_revision_rejects_missing_wrong_or_unexpected_bank(
    tmp_path, declared, expected
):
    path, _, payload = write_payload(tmp_path)
    if declared is not None:
        payload["encoders"]["nv_reason"]["encoder_revision"] = declared
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Image encoder revision mismatch"):
        cli.load_image_features(path, "case-1", expected)


def test_matching_encoder_revision_is_accepted_and_receipted(tmp_path):
    path, _, payload = write_payload(tmp_path)
    payload["encoders"]["nv_reason"]["encoder_revision"] = "revision-a"
    path.write_text(json.dumps(payload))
    features, receipt = cli.load_image_features(
        path, "case-1", {"nv_reason": "revision-a"}
    )
    assert set(features) == {"nv_reason"}
    assert receipt["nv_reason"]["encoder_revision"] == "revision-a"


@pytest.mark.parametrize(
    "array",
    [
        np.array([[1.0, 2.0]]),
        np.array(1.0),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1.0, -np.inf]),
    ],
)
def test_nondimensional_or_nonfinite_vectors_are_rejected_after_valid_checksum(
    tmp_path, array
):
    path, _, _ = write_payload(tmp_path, array)
    with pytest.raises(ValueError, match="finite one-dimensional"):
        cli.load_image_features(path, "case-1")


def test_numpy_object_arrays_are_never_unpickled(tmp_path):
    path, _, _ = write_payload(tmp_path, np.array([{"unsafe": "object"}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        cli.load_image_features(path, "case-1")


def test_missing_manifest_and_explicit_missing_banks_return_no_features(tmp_path):
    assert cli.load_image_features(None, "case-1") == ({}, {})
    path = tmp_path / "features.json"
    path.write_text(
        json.dumps({"patient_id": "case-1", "encoders": dict.fromkeys(cli.BANK_ORDER)})
    )
    assert cli.load_image_features(path, "case-1") == ({}, {})


def test_feature_manifest_labels_targets_and_free_text_are_not_returned(tmp_path):
    path, _, payload = write_payload(tmp_path)
    before = cli.load_image_features(path, "case-1")
    payload.update(label=1, targets=[99999], prompt="hidden outcome")
    payload["encoders"]["nv_reason"].update(label=1, targets=[99999])
    path.write_text(json.dumps(payload))
    after = cli.load_image_features(path, "case-1")
    np.testing.assert_array_equal(before[0]["nv_reason"], after[0]["nv_reason"])
    assert before[1] == after[1]
    assert set(after[0]) == set(after[1]) == {"nv_reason"}


def test_baseline_clinical_features_ignore_labels_future_values_and_ids():
    baseline = {
        "patient_id": "one",
        "task": "fibrosis",
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_age": 65,
        "baseline_week": -2,
        "landmark_week": 0,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
    }
    poisoned = copy.deepcopy(baseline)
    poisoned.update(
        patient_id="another",
        label=1,
        targets=[{"fvc_ml": 99999}],
        prompt="future outcome",
        raw_rows=[{"future": 99999}],
        features_path="not-read.npy",
    )
    np.testing.assert_array_equal(
        clinical_features([baseline]), clinical_features([poisoned])
    )


@pytest.mark.parametrize("failure", ["protocol", "parent", "protocol_source"])
def test_cli_checkpoint_identity_checks_precede_parent_model_loading(
    tmp_path, monkeypatch, failure
):
    cfg = {
        "input_protocol": cli.INPUT_PROTOCOL,
        "parent_checkpoint": str(tmp_path / "parent"),
        "parent_checkpoint_sha256": {"parent.bin": "expected"},
        "input_protocol_source_sha256": "incorrect-source-hash",
    }
    if failure == "protocol":
        cfg["input_protocol"] = "other_protocol"
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cli.MultiEncoderFusionPredictor,
        "load",
        lambda *_: SimpleNamespace(config=cfg),
    )
    monkeypatch.setattr(
        cli,
        "checkpoint_identity",
        lambda _: (
            {"parent.bin": "tampered"}
            if failure == "parent"
            else cfg["parent_checkpoint_sha256"]
        ),
    )

    def forbidden_load(*_args, **_kwargs):
        pytest.fail("Parent weights must not load after failed identity checks")

    monkeypatch.setattr(cli, "load_fusion_model", forbidden_load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_multi_encoder_lung.py",
            "--record-json",
            str(tmp_path / "unread-input.json"),
            "--checkpoint",
            str(tmp_path / "checkpoint"),
            "--output",
            str(tmp_path / "output.json"),
        ],
    )
    message = {
        "protocol": "different clinical input protocol",
        "parent": "parent checkpoint changed",
        "protocol_source": "protocol implementation changed",
    }[failure]
    with pytest.raises(ValueError, match=message):
        cli.main()
