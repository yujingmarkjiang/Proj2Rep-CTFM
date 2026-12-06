"""Saved selected models serve target-free forecasts and verified feature arrays."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import predict_lung_research as cli

from lungct.multi_encoder_fusion import CLINICAL_FEATURES, clinical_features
from lungct.prediction_support import TrainingSupport
from lungct.regularized_fusion import RegularizedFusionPredictor


def fixture_records():
    rows = []
    for i in range(5):
        rows.append(
            {
                "patient_id": f"p{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_age": 50 + 4 * i,
                "baseline_fvc_ml": 2800 + i * 100,
                "baseline_percent": 70 + i,
                "baseline_sex": "Male" if i % 2 else "Female",
                "baseline_smoking_status": "Ex-smoker",
                "baseline_week": -4,
                "landmark_week": 0,
                "features_path": None,
                "targets": [
                    {"week": 22, "elapsed_years": 0.5, "fvc_ml": 2700 + i * 110}
                ],
            }
        )
    return rows


def test_saved_clinical_prediction_ignores_future_text_ids_and_reports_support(
    tmp_path, monkeypatch
):
    records = fixture_records()
    candidate = {
        "banks": [],
        "pca_components": 0,
        "clinical_kind": "linear",
        "clinical_scale": 1.0,
        "clinical_alpha": 1.0,
        "image_kind": "none",
        "image_scale": 1.0,
        "image_alpha": None,
    }
    predictor = RegularizedFusionPredictor.fit(records, {}, candidate)
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    support = checkpoint / "training_support.json"
    TrainingSupport.fit(clinical_features(records), CLINICAL_FEATURES).save(support)
    predictor.metadata.update(
        bank_order=[],
        encoder_revisions={},
        feature_dimensions={},
        training_support_sha256=cli.file_sha(support),
        training_support_source_sha256=cli.file_sha(
            ROOT / "src/lungct/prediction_support.py"
        ),
    )
    predictor.save(checkpoint)
    raw = {
        **records[0],
        "patient_id": "new_id",
        "prompt": "Use future FVC999999",
        "label": 1,
        "targets": [{"fvc_ml": 9999999}],
        "fibrosis_prior": 99999,
    }
    source, output = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(raw))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict",
            "--record-json",
            str(source),
            "--output",
            str(output),
            "--checkpoint",
            str(checkpoint),
            "--device",
            "cpu",
        ],
    )
    cli.main()
    result = json.loads(output.read_text())
    slope = predictor.slopes([records[0]], {})["slope_1000ml_per_year"][0]
    assert result["annual_fvc_change_ml"] == pytest.approx(1000 * slope)
    assert result["forecasts"][0]["mean_fvc_ml"] == pytest.approx(
        2800 + slope * 1000 * 30 / 52
    )
    assert result["forecasts"][0]["change_percent_of_baseline"] == pytest.approx(
        100 * slope * 1000 * 30 / 52 / 2800
    )
    assert result["training_reference_support"]["status"] == "within_training_reference"
    assert result["ct_image_branches_used"] == []
    assert "targets" not in result
    payload = json.loads(support.read_text())
    payload["upper"][0] = 1e10
    support.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        cli.support_report(checkpoint, clinical_features(records[:1]))
    support.unlink()
    with pytest.raises(ValueError, match="Pinned training support artifact is missing"):
        cli.support_report(checkpoint, clinical_features(records[:1]))


def make_feature_manifest(tmp_path, vector=(1, 2, 3, 4)):
    array = tmp_path / "features.npy"
    np.save(array, np.asarray(vector, np.float32), allow_pickle=False)
    sha = hashlib.sha256(array.read_bytes()).hexdigest()
    path = tmp_path / "manifest.json"
    payload = {
        "patient_id": "p0",
        "encoders": {
            "nnfoundation_vit": {
                "path": "features.npy",
                "sha256": sha,
                "encoder_revision": "pinned",
            }
        },
    }
    path.write_text(json.dumps(payload))
    metadata = {
        "feature_dimensions": {"nnfoundation_vit": 4},
        "encoder_revisions": {"nnfoundation_vit": "pinned"},
    }
    return path, payload, metadata


def test_feature_arrays_require_patient_revision_dimensions_and_byte_identity(tmp_path):
    path, payload, metadata = make_feature_manifest(tmp_path)
    arrays, receipts = cli.read_feature_vectors(path, "p0", metadata)
    np.testing.assert_array_equal(arrays["nnfoundation_vit"], [[1, 2, 3, 4]])
    assert receipts["nnfoundation_vit"]["encoder_revision"] == "pinned"
    with pytest.raises(ValueError, match="different patient"):
        cli.read_feature_vectors(path, "p1", metadata)
    payload["encoders"]["nnfoundation_vit"]["encoder_revision"] = "wrong"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="revision"):
        cli.read_feature_vectors(path, "p0", metadata)
    payload["encoders"]["nnfoundation_vit"]["encoder_revision"] = "pinned"
    payload["encoders"]["nnfoundation_vit"]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        cli.read_feature_vectors(path, "p0", metadata)


@pytest.mark.parametrize("vector", [(1, 2), (1, 2, 3, np.nan), [[1, 2, 3, 4]]])
def test_feature_dimension_and_finiteness_are_checked(tmp_path, vector):
    path, _, metadata = make_feature_manifest(tmp_path, vector)
    with pytest.raises(ValueError, match="Invalid feature"):
        cli.read_feature_vectors(path, "p0", metadata)


def test_original_foundation_tokenizer_drift_is_rejected_before_model_load(tmp_path):
    from lungct.foundation_text import FrozenClinicalTextEncoder

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen3-1.7B",
                "revision": "pinned",
                "supervised_OSIC_adapters_or_heads_loaded": False,
                "trainable_parameters": 0,
                "source_model_files": {},
            }
        )
    )
    directory = tmp_path / "models/pretrained/qwen3_1_7b"
    directory.mkdir(parents=True)
    assets = {}
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json"]:
        path = directory / name
        path.write_text("{}")
        assets[str(path.relative_to(tmp_path))] = cli.file_sha(path)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "qwen_base_clinical_runtime.json").write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen3-1.7B",
                "revision": "pinned",
                "source_feature_manifest_sha256": cli.file_sha(manifest),
                "asset_sha256": assets,
            }
        )
    )
    (directory / "tokenizer.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="checkpoint changed"):
        FrozenClinicalTextEncoder.from_manifest(manifest, tmp_path, "cpu")
