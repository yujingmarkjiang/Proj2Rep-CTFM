"""Saved-artifact inference parity, clocks and local-input validation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import predict_osic_fvc

from lungct.forecast import SlopeHead


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def artifacts(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    preprocessing = {
        "clinical_mean": np.linspace(0.1, 0.9, 9),
        "clinical_scale": np.arange(1, 10),
        "ct_mean": np.zeros(512),
        "ct_scale": np.full(512, 2.0),
        "pca_mean": np.full(512, 0.25),
        "pca_components": np.eye(512)[:2],
    }
    np.savez(run / "preprocessing.npz", **preprocessing)
    clinical_coef = np.zeros(10)
    clinical_coef[0], clinical_coef[-1] = 0.2, -0.4
    fused_coef = np.zeros(12)
    fused_coef[9], fused_coef[-1] = 0.1, -0.2
    np.savez(
        run / "ridge_heads.npz",
        clinical_ridge=clinical_coef,
        ct_clinical_ridge=fused_coef,
    )
    torch.manual_seed(5)
    model = SlopeHead(11, hidden=4)
    save_file(model.state_dict(), run / "best_head.safetensors")
    summary = {
        "selected_model_by_validation": "ct_clinical_ridge",
        "checkpoint": "best_head.safetensors",
        "checkpoint_sha256": digest(run / "best_head.safetensors"),
        "study_config": {
            "mlp_hidden": 4,
            "clinical_feature_names": predict_osic_fvc.CLINICAL_NAMES,
        },
    }
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "selection_locked_before_test.json").write_text(
        json.dumps({"selected_model": "ct_clinical_ridge"})
    )
    features = np.full(512, 2.0, dtype=np.float32)
    feature_path = tmp_path / "features.npy"
    np.save(feature_path, features)
    record = {
        "patient_id": "example",
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_age": 60,
        "baseline_week": -4,
        "landmark_week": 0,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "features_path": str(feature_path),
        "features_sha256": digest(feature_path),
    }
    return run, record, model, preprocessing


def test_saved_preprocessing_ridge_and_physiological_clock(artifacts):
    run, record, _head, _preprocessing = artifacts
    result = predict_osic_fvc.predict_record(record, [48, 100], run)
    
    assert result["model"] == "ct_clinical_ridge"
    assert result["annual_fvc_change_ml_per_year"] == pytest.approx(-125)
    assert [p["predicted_fvc_ml"] for p in result["predictions"]] == pytest.approx(
        [2875, 2750]
    )
    assert result["predictions"][0]["elapsed_from_baseline_weeks"] == 52
    assert result["predictions"][0]["forecast_lead_from_landmark_weeks"] == 48


def test_safe_saved_mlp_matches_direct_prediction(artifacts):
    run, record, head, preprocessing = artifacts
    clinical = np.asarray(predict_osic_fvc.clinical_vector(record))
    clinical = (clinical - preprocessing["clinical_mean"]) / preprocessing[
        "clinical_scale"
    ]
    inputs = torch.tensor(
        np.concatenate([clinical, [0.75, 0.75]])[None], dtype=torch.float32
    )
    with torch.inference_mode():
        slope = head(inputs).item()
    result = predict_osic_fvc.predict_record(record, [48], run, "ct_clinical_mlp")
    assert result["predictions"][0]["predicted_fvc_ml"] == pytest.approx(
        3000 + 1000 * slope
    )


def test_persistence_and_clinical_model_do_not_require_ct_features(artifacts):
    run, record, _head, _preprocessing = artifacts
    record.pop("features_path")
    record.pop("features_sha256")
    result = predict_osic_fvc.predict_record(record, [48], run, "persistence")
    assert result["predictions"][0]["predicted_fvc_ml"] == 3000
    clinical = predict_osic_fvc.predict_record(record, [48], run, "clinical_ridge")
    assert np.isfinite(clinical["predictions"][0]["predicted_fvc_ml"])


def test_future_labels_and_covariates_never_enter_inputs(artifacts):
    run, record, _head, _preprocessing = artifacts
    first = predict_osic_fvc.predict_record(record, [48], run)
    record.update(
        targets=[{"week": 48, "fvc_ml": 999999}],
        future_age=-500,
        followup_percent=float("nan"),
    )
    second = predict_osic_fvc.predict_record(record, [48], run)
    assert first == second
    assert not second["provenance"]["future_covariates_or_labels_used"]


@pytest.mark.parametrize("weeks", [[0], [-1], [float("nan")], []])
def test_invalid_or_nonfuture_horizons_rejected(artifacts, weeks):
    run, record, _head, _preprocessing = artifacts
    with pytest.raises(ValueError, match="weeks"):
        predict_osic_fvc.predict_record(record, weeks, run)


def test_invalid_baseline_clock_and_nonfinite_covariates_rejected(artifacts):
    run, record, _head, _preprocessing = artifacts
    with pytest.raises(ValueError, match="baseline_week"):
        predict_osic_fvc.predict_record({**record, "baseline_week": 2}, [48], run)
    with pytest.raises(ValueError, match="finite"):
        predict_osic_fvc.predict_record(
            {**record, "baseline_age": float("inf")}, [48], run
        )


def test_feature_hash_shape_and_nonfinite_values_rejected(artifacts):
    run, record, _head, _preprocessing = artifacts
    with pytest.raises(ValueError, match="hash"):
        predict_osic_fvc.predict_record(
            {**record, "features_sha256": "incorrect"}, [48], run
        )
    record.pop("features_sha256")
    np.save(record["features_path"], np.zeros(511))
    with pytest.raises(ValueError, match="CT features"):
        predict_osic_fvc.predict_record(record, [48], run)
    np.save(record["features_path"], np.full(512, np.inf))
    with pytest.raises(ValueError, match="CT features"):
        predict_osic_fvc.predict_record(record, [48], run)


def test_checkpoint_hash_mismatch_is_rejected(artifacts):
    run, record, _head, _preprocessing = artifacts
    checkpoint = run / "best_head.safetensors"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checkpoint hash"):
        predict_osic_fvc.predict_record(record, [48], run, "ct_clinical_mlp")
