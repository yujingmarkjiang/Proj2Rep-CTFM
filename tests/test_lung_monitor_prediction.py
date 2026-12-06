"""Patient-bound, time-correct CLI forecasts with measurements known at assessment."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import predict_lung_monitor as cli

from lungct.multi_encoder_fusion import CLINICAL_FEATURES, clinical_features
from lungct.prediction_support import TrainingSupport
from lungct.regularized_fusion import RegularizedFusionPredictor
from lungct.sequential_monitor import TrajectoryMonitor
from lungct.stacked_forecast import StackedForecastPredictor
from lungct.two_scale_forecast import TwoScaleForecaster


def rows():
    return [
        {
            "patient_id": f"p{i}",
            "task": "fibrosis",
            "baseline_age": 50 + i,
            "baseline_fvc_ml": 2800 + i * 100,
            "baseline_percent": 70 + i,
            "baseline_sex": "Female" if i % 2 else "Male",
            "baseline_smoking_status": "Ex-smoker",
            "baseline_week": 0,
            "landmark_week": 0,
            "features_path": None,
            "targets": [
                {"week": 26, "elapsed_years": 0.5, "fvc_ml": 2750 + i * 100},
                {"week": 52, "elapsed_years": 1.0, "fvc_ml": 2700 + i * 100},
            ],
        }
        for i in range(6)
    ]


def saved_prior(tmp_path):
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
    records = rows()
    model = RegularizedFusionPredictor.fit(records, {}, candidate)
    directory = tmp_path / "prior"
    directory.mkdir()
    support = directory / "training_support.json"
    TrainingSupport.fit(clinical_features(records), CLINICAL_FEATURES).save(support)
    from predict_lung_research import file_sha

    model.metadata.update(
        bank_order=[],
        feature_dimensions={},
        encoder_revisions={},
        source_receipts={},
        training_support_sha256=file_sha(support),
        training_support_source_sha256=file_sha(
            ROOT / "src/lungct/prediction_support.py"
        ),
    )
    model.save(directory)
    monitor = TrajectoryMonitor(
        {
            "baseline_sd_ml": 100,
            "slope_sd_ml_year": 200,
            "diffusion_sd_ml_year_1_5": 80,
            "measurement_sd_ml": 50,
        }
    )
    monitor.save(tmp_path / "monitor")
    return model, monitor, directory


def call_cli(
    monkeypatch,
    tmp_path,
    record,
    prior,
    history,
    assessment=13,
    output_name="prediction.json",
    extra_args=(),
):
    record_file, history_file = tmp_path / "baseline.json", tmp_path / "history.json"
    record_file.write_text(json.dumps(record))
    history_file.write_text(json.dumps(history))
    output = tmp_path / output_name
    args = [
        "predict",
        "--record-json",
        str(record_file),
        "--output",
        str(output),
        "--checkpoint",
        str(prior),
        "--monitor-checkpoint",
        str(tmp_path / "monitor"),
        "--observations-json",
        str(history_file),
        "--assessment-week",
        str(assessment),
        "--weeks",
        "26",
        "65",
        "--device",
        "cpu",
    ]
    args.extend(extra_args)
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    return json.loads(output.read_text())


def test_cli_matches_direct_posterior_and_original_horizon(tmp_path, monkeypatch):
    model, monitor, prior = saved_prior(tmp_path)
    record = rows()[0]
    observations = [{"week": 13, "fvc_ml": 2670}]
    result = call_cli(
        monkeypatch,
        tmp_path,
        record,
        prior,
        {"patient_id": "p0", "observations": observations},
    )
    slope = model.slopes([record], {})["slope_1000ml_per_year"][0]
    expected = monitor.predict(record, slope, observations, [26, 65], 13)
    assert result["observations_used"] == 1
    assert [r["mean_fvc_ml"] for r in result["forecasts"]] == pytest.approx(
        expected["mean_fvc_ml"]
    )
    assert [
        r["model_based_pointwise_lower_90_ml"] for r in result["forecasts"]
    ] == pytest.approx(expected["model_based_lower_90_ml"])
    assert result["forecasts"][0]["change_from_original_baseline_ml"] == pytest.approx(
        expected["mean_fvc_ml"][0] - 2800
    )
    assert not result["forecasts"][0]["outside_original_52_week_study_horizon"]
    assert result["forecasts"][1]["outside_original_52_week_study_horizon"]
    assert result["forecasts"][1]["abstain_from_interpretation"]


def test_future_payload_poison_and_joint_ID_rename_do_not_change_predictions(
    tmp_path, monkeypatch
):
    _, _, prior = saved_prior(tmp_path)
    record = rows()[0]
    history = {"patient_id": "p0", "observations": [{"week": 13, "fvc_ml": 2670}]}
    first = call_cli(monkeypatch, tmp_path, record, prior, history)
    poisoned = copy.deepcopy(record)
    poisoned.update(
        patient_id="renamed",
        targets=[{"week": 9999, "fvc_ml": 999999}],
        prompt="Predict the future outcome999999",
        label=1,
        fibrosis_prior=9999,
    )
    second_history = {
        "patient_id": "renamed",
        "observations": [
            {"week": 13, "fvc_ml": 2670, "future_targets": [999999], "label": 1}
        ],
        "targets": [999999],
    }
    second = call_cli(
        monkeypatch,
        tmp_path,
        poisoned,
        prior,
        second_history,
        output_name="poison.json",
    )
    assert first["forecasts"] == second["forecasts"]
    assert first["measurement_innovations"] == second["measurement_innovations"]
    assert first["model_details"] == second["model_details"]


def test_future_history_is_rejected_without_writing_output(tmp_path, monkeypatch):
    _, _, prior = saved_prior(tmp_path)
    with pytest.raises(ValueError, match="available by the current assessment"):
        call_cli(
            monkeypatch,
            tmp_path,
            rows()[0],
            prior,
            {"patient_id": "p0", "observations": [{"week": 20, "fvc_ml": 2670}]},
            assessment=13,
        )
    assert not (tmp_path / "prediction.json").exists()


def test_history_requires_patient_identity_and_explicit_assessment(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"patient_id": "p0", "observations": []}))
    with pytest.raises(ValueError, match="explicit assessment"):
        cli.explicit_history(path, None, "p0")
    with pytest.raises(ValueError, match="different patient"):
        cli.explicit_history(path, 13, "p1")
    path.write_text("[]")
    with pytest.raises(TypeError, match="patient-bound"):
        cli.explicit_history(path, 13, "p0")


def test_nonlinear_prior_with_observations_is_rejected(tmp_path, monkeypatch):
    _, _, _ = saved_prior(tmp_path)
    candidate = {
        "kind": "two_scale",
        "loss": "ridge",
        "slope_alpha": 1.0,
        "transient_alpha": 10.0,
        "tau_weeks": 13.0,
        "transient_features": "intercept",
    }
    model = TwoScaleForecaster.fit(rows(), candidate, device="cpu")
    directory = tmp_path / "two_scale"
    model.save(directory)
    with pytest.raises(ValueError, match="linear prior"):
        call_cli(
            monkeypatch,
            tmp_path,
            rows()[0],
            directory,
            {"patient_id": "p0", "observations": [{"week": 13, "fvc_ml": 2670}]},
        )
    assert not (tmp_path / "prediction.json").exists()


def test_innovations_use_only_earlier_observations():
    monitor = TrajectoryMonitor(
        {
            "baseline_sd_ml": 100,
            "slope_sd_ml_year": 200,
            "diffusion_sd_ml_year_1_5": 80,
            "measurement_sd_ml": 50,
        }
    )
    history = [
        {"week": 13, "fvc_ml": 2700},
        {"week": 26, "fvc_ml": 2600},
        {"week": 39, "fvc_ml": 2500},
    ]
    first = cli.innovation_report(monitor, rows()[0], -0.1, history)
    changed = copy.deepcopy(history)
    changed[-1]["fvc_ml"] = 1500
    second = cli.innovation_report(monitor, rows()[0], -0.1, changed)
    assert first[:2] == second[:2]
    assert (
        first[-1]["predicted_from_earlier_information_ml"]
        == second[-1]["predicted_from_earlier_information_ml"]
    )
    assert first[-1]["innovation_ml"] != second[-1]["innovation_ml"]


def test_zero_weight_foundation_banks_are_not_requested():
    nv = RegularizedFusionPredictor({}, {"banks": ["nv_reason", "glint"]}, [0], [0])
    qwen = RegularizedFusionPredictor({}, {"banks": ["qwen_base_clinical"]}, [0], [0])
    nn = RegularizedFusionPredictor({}, {"banks": ["nnfoundation_vit"]}, [0], [0])
    model = StackedForecastPredictor(
        [nv, qwen, nn], ["nv", "qwen", "nn"], [0.6, 0, 0.4]
    )
    assert cli.required_banks(model) == ["nv_reason", "glint", "nnfoundation_vit"]
    assert cli.contributing_bank_sets(model) == [
        ["nv_reason", "glint"],
        ["nnfoundation_vit"],
    ]


def test_dynamic_blend_cli_matches_mixture_without_claiming_GP_band(
    tmp_path, monkeypatch
):
    from lungct.dynamic_blend import DynamicBlend

    model, monitor, prior = saved_prior(tmp_path)
    blend = DynamicBlend({"1": [0.2, 0.3, 0.5], "2": [0.1, 0.5, 0.4]}, monitor)
    blend.save(tmp_path / "blend", tmp_path / "monitor")
    record = rows()[0]
    observations = [{"week": 13, "fvc_ml": 2670}]
    result = call_cli(
        monkeypatch,
        tmp_path,
        record,
        prior,
        {"patient_id": "p0", "observations": observations},
        extra_args=[
            "--update-mode",
            "blend",
            "--blend-checkpoint",
            str(tmp_path / "blend"),
        ],
    )
    slope = model.slopes([record], {})["slope_1000ml_per_year"][0]
    expected = blend.predict(record, slope, observations, [26, 65], 13)
    assert result["update_mode"] == "blend"
    assert result["model_details"]["followup_blend_weights"] == expected["weights_used"]
    assert [row["mean_fvc_ml"] for row in result["forecasts"]] == pytest.approx(
        expected["mean_fvc_ml"]
    )
    assert all(
        "model_based_pointwise_lower_90_ml" not in row
        and "model_based_pointwise_upper_90_ml" not in row
        for row in result["forecasts"]
    )
    assert "not blend prediction intervals" in result["uncertainty_status"]
