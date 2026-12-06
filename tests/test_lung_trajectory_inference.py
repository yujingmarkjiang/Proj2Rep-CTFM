"""Saved whitening/penalty replay and causal PFT update boundaries."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import predict_lung_trajectory as inference


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def saved(tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "selected_development_model.json").write_text(
        json.dumps(
            {
                "candidate": "example/global",
                "dimensions": 3,
                "clinical_penalty": 4,
                "image_penalty": 16,
                "scope": "development only",
            }
        )
    )
    (directory / "locked_config.json").write_text(json.dumps({"pca_whiten": True}))
    coefficient = np.zeros(12)
    coefficient[9], coefficient[10], coefficient[11] = -0.3, 0.4, -0.2
    np.savez(
        directory / "selected_development_model.npz",
        clinical_mean=np.zeros(9),
        clinical_scale=np.ones(9),
        coefficients=coefficient,
        image_mean=np.array([1, 2, 3]),
        image_scale=np.array([2, 4, 1]),
        pca_mean=np.array([0.5, 0.5, 0.5]),
        pca_components=np.eye(3)[:2],
        pca_variance=np.array([4, 9]),
    )
    (directory / "final_training_noise.json").write_text(
        json.dumps(
            {
                "measurement_sd_ml": 50,
                "slope_sd_ml_per_year": 100,
                "process_noise": 0,
                "training_patient_ids": ["train-a", "train-b"],
                "scope": "full development only",
            }
        )
    )
    path = tmp_path / "image.npy"
    np.save(path, np.array([5, 10, 7]))
    record = {
        "patient_id": "example-patient",
        "baseline_fvc_ml": 3000,
        "baseline_percent": 80,
        "baseline_age": 60,
        "baseline_week": -4,
        "landmark_week": 0,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "features_path": str(path),
        "features_sha256": sha(path),
        "feature_bank": "example/global",
    }
    return directory, record


def test_whitening_penalty_scale_and_constant_column_match_saved_design(saved):
    directory, record = saved
    prior = inference.load_slope_prior(record, directory)
    
    
    
    assert prior["slope_ml_per_year"] == pytest.approx(-200)
    result = inference.predict_trajectory(record, [48], directory)
    assert result["predictions"][0]["mean_fvc_ml"] == pytest.approx(2800)
    assert result["intervals"]["level"] == 0.9
    assert not result["intervals"]["clinically_calibrated"]


def test_known_update_changes_state_but_not_initial_static_prior(saved):
    directory, record = saved
    original = inference.predict_trajectory(record, [52], directory, as_of_week=26)
    updated = inference.predict_trajectory(
        record, [52], directory, as_of_week=26, updates=[{"week": 26, "fvc_ml": 2400}]
    )
    assert updated["known_pft_updates_used"] == 1
    assert (
        updated["predictions"][0]["mean_fvc_ml"]
        < original["predictions"][0]["mean_fvc_ml"]
    )
    assert updated["prior"] == original["prior"]


def test_future_updates_are_not_used_for_an_earlier_forecast(saved):
    directory, record = saved
    original = inference.predict_trajectory(record, [10], directory, as_of_week=0)
    future = inference.predict_trajectory(
        record,
        [10],
        directory,
        as_of_week=0,
        updates=[{"week": 20, "fvc_ml": float("nan")}],
    )
    assert original["predictions"] == future["predictions"]
    assert original["posterior"] == future["posterior"]
    assert future["future_pft_updates_ignored"] == 1
    assert future["known_pft_updates_used"] == 0


def test_forecast_and_chronological_sort_do_not_mutate_inputs(saved):
    directory, record = saved
    record["updates"] = [{"week": 26, "fvc_ml": 2700}, {"week": 12, "fvc_ml": 2800}]
    before = copy.deepcopy(record)
    first = inference.predict_trajectory(record, [52, 40], directory, as_of_week=26)
    second = inference.predict_trajectory(record, [40, 52], directory, as_of_week=26)
    assert record == before
    assert first["predictions"] == second["predictions"][::-1]
    assert [row["week"] for row in first["history"]] == [-4, 12, 26]


def test_clinical_fallback_does_not_open_or_require_image(saved):
    directory, record = saved
    (directory / "selected_development_model.json").write_text(
        json.dumps(
            {
                "candidate": "clinical",
                "dimensions": 0,
                "clinical_penalty": 1,
                "image_penalty": None,
            }
        )
    )
    coefficient = np.zeros(10)
    coefficient[9] = -0.1
    np.savez(
        directory / "selected_development_model.npz",
        clinical_mean=np.zeros(9),
        clinical_scale=np.ones(9),
        coefficients=coefficient,
    )
    record.pop("features_path")
    record.pop("features_sha256")
    record.pop("feature_bank")
    result = inference.predict_trajectory(record, [48], directory)
    assert result["candidate"] == "clinical"
    assert result["prior"]["slope_ml_per_year"] == -100
    assert result["provenance"]["features"] is None


def test_selected_feature_bank_mismatch_is_rejected(saved):
    directory, record = saved
    with pytest.raises(ValueError, match="feature_bank"):
        inference.predict_trajectory(
            {**record, "feature_bank": "wrong/global"}, [48], directory
        )


def test_time_and_observation_noise_input_boundaries(saved):
    directory, record = saved
    with pytest.raises(ValueError, match="as-of"):
        inference.predict_trajectory(record, [10], directory, as_of_week=-1)
    with pytest.raises(ValueError, match="at/after"):
        inference.predict_trajectory(record, [10], directory, as_of_week=20)
    with pytest.raises(ValueError, match="initial baseline"):
        inference.predict_trajectory(
            record, [10], directory, updates=[{"week": -4, "fvc_ml": 3000}]
        )


def test_feature_hash_and_nonpositive_whitening_variance_rejected(saved):
    directory, record = saved
    with pytest.raises(ValueError, match="SHA-256"):
        inference.predict_trajectory(
            {**record, "features_sha256": "incorrect"}, [48], directory
        )
    with np.load(
        directory / "selected_development_model.npz", allow_pickle=False
    ) as data:
        values = {key: data[key] for key in data.files}
    values["pca_variance"] = np.array([0.0, 9.0])
    np.savez(directory / "selected_development_model.npz", **values)
    with pytest.raises(ValueError, match="variance"):
        inference.predict_trajectory(record, [48], directory)
