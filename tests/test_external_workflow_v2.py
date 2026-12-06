"""Whole-cohort denominators, paired panels and frozen feature integrity."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lungct.external_validation import file_sha, paired_metrics
from lungct.external_workflow_v2 import (
    full_outcome_flow,
    observed_arrays,
    paired_panel,
    prediction_contrast_diagnostic,
    prediction_flow,
    read_source_flow,
    validate_snapshot_flow,
)


def cli():
    spec = importlib.util.spec_from_file_location(
        "external_validation_v2_test", ROOT / "scripts/external_validation_v2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config():
    return {
        "arms": {"CT": "unused", "text": "unused", "clinical": "unused"},
        "primary_arm": "CT",
        "reference_arm": "text",
        "forecast_days": 182,
        "outcome_window_days": 28,
        "bootstrap_seed": 1,
        "bootstrap_repetitions": 100,
    }


def flow_row(patient, eligible=True, unavailable=None):
    return {
        "patient_id": patient,
        "cohort_id": "EXTERNAL",
        "site_id": "A",
        "landmark_eligible": eligible,
        "assessment_day": 80 if eligible else None,
        "exclusion_reason": None if eligible else "diagnosis_not_IPF",
        "snapshot_unavailable_reason": unavailable,
    }


@pytest.fixture
def flow():
    return [
        flow_row("A"),
        flow_row("B"),
        flow_row("C"),
        flow_row("D", unavailable="baseline_percent_unavailable"),
        flow_row("E", False),
    ]


def prediction(patient, ct=2450, text=2500, clinical=2600):
    values = {"CT": ct, "text": text, "clinical": clinical, "latest_fvc": 2550}
    return {
        "patient_id": patient,
        "site_id": "A",
        "assessment_day": 80,
        "target_day": 262,
        "predictions_ml": values,
        "arm_status": {
            key: "predicted" if value is not None else "feature_array_missing"
            for key, value in values.items()
        },
    }


@pytest.fixture
def predictions():
    return [prediction("A"), prediction("B", ct=None), prediction("C", text=None)]


def actual(patient, measurements=None, **kwargs):
    return {
        "patient_id": patient,
        "measurements": measurements or [],
        "death_day": None,
        "transplant_day": None,
        "last_contact_day": 400,
        "missing_reason": None,
        "vital_status_at_target": "alive",
        "lung_status_at_target": "native",
        **kwargs,
    }


@pytest.fixture
def outcomes():
    return [
        actual("A", [{"day": 262, "fvc_ml": 2450}]),
        actual("B", missing_reason="unable_to_attend"),
        actual("C", death_day=200, vital_status_at_target="dead"),
        actual("D", vital_status_at_target="unknown", missing_reason="lost_followup"),
    ]


def test_coverage_retains_both_missing_inputs_and_missing_ct(flow, predictions, config):
    result = prediction_flow(flow, predictions, config)
    assert result["source_people"] == 5
    assert result["landmark_eligible_people"] == 4
    assert result["eligible_without_snapshots"] == 1
    assert result["common_primary_forecasts"] == 1
    assert result["common_primary_coverage_fraction"] == 0.25
    assert result["by_arm"]["CT"]["successful_patients"] == 2
    assert result["by_arm"]["clinical"]["coverage_fraction"] == 0.75
    assert sum(result["by_arm"]["CT"]["unavailable_by_reason"].values()) == 2


def test_source_flow_rejects_silent_patient_omission(flow):
    snapshots = [
        {
            "patient_id": "A",
            "site_id": "A",
            "cohort_id": "EXTERNAL",
            "assessment_day": 80,
        }
    ]
    with pytest.raises(ValueError, match="silently omitted"):
        validate_snapshot_flow(flow, snapshots)
    with pytest.raises(ValueError, match="neither predictions"):
        prediction_flow(
            flow, [], {"arms": {}, "primary_arm": "P", "reference_arm": "R"}
        )


def test_snapshot_and_source_must_match_at_prediction_time(flow):
    snapshots = [
        {"patient_id": p, "site_id": "A", "cohort_id": "EXTERNAL", "assessment_day": 80}
        for p in ["A", "B", "C"]
    ]
    assert len(validate_snapshot_flow(flow, snapshots)) == 4
    snapshots[0]["assessment_day"] = 81
    with pytest.raises(ValueError, match="disagree"):
        validate_snapshot_flow(flow, snapshots)


def test_all_eligible_outcome_denominator_includes_model_failures(
    flow, outcomes, config
):
    result = full_outcome_flow(flow, outcomes, config)
    assert result["eligible_people"] == 4
    assert result["outcome_status_counts"] == {
        "observed": 1,
        "no_fvc_in_target_window": 1,
        "death_before_nominal_target": 1,
        "unknown_vital_or_transplant_status_at_target": 1,
    }
    with pytest.raises(ValueError, match="Every eligible"):
        full_outcome_flow(flow, outcomes[:-1], config)


def test_primary_panel_and_secondary_panels_have_explicit_different_support(
    predictions, outcomes, config
):
    paired, actuals, subconfig = paired_panel(predictions, outcomes, config)
    assert [r["patient_id"] for r in paired] == ["A"]
    result = paired_metrics(paired, actuals, subconfig)
    assert result["primary_paired_delta_mae_ml"] == -50
    assert result["evaluable_patients"] == 1
    secondary, actuals, subconfig = paired_panel(
        predictions, outcomes, config, "clinical", "latest_fvc"
    )
    assert len(secondary) == 3
    assert set(secondary[0]["predictions_ml"]) == {"clinical", "latest_fvc"}
    result = paired_metrics(secondary, actuals, subconfig)
    assert result["evaluable_patients"] == 1
    assert result["primary_paired_delta_mae_ml"] == 50


def test_calibration_uses_one_eligible_actual_per_patient(
    predictions, outcomes, config
):
    paired, actuals, _ = paired_panel(predictions, outcomes, config)
    y, p, sites, patients = observed_arrays(paired, actuals, config, "CT")
    assert y.tolist() == p.tolist() == [2450]
    assert sites == ["A"] and patients == ["A"]


def test_pre_outcome_contrast_ceiling_uses_only_complete_paired_predictions(
    predictions, config
):
    before = copy.deepcopy(predictions)
    report = prediction_contrast_diagnostic(predictions, config)
    assert report["paired_forecast_patients"] == 1
    assert report["mean_prediction_separation_ceiling_ml"] == 50
    assert report["future_outcome_values_read"] == 0
    for y in [1, 2400, 2450, 2475, 2500, 4000]:
        assert (
            abs(abs(2450 - y) - abs(2500 - y))
            <= report["mean_prediction_separation_ceiling_ml"]
        )
    assert predictions == before


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["predictions_ml"].update(CT=float("nan")),
        lambda r: r["arm_status"].update(CT="missing"),
        lambda r: r.update(target_day=270),
        lambda r: r.update(site_id="B"),
    ],
)
def test_prediction_failure_and_time_statuses_cannot_contradict(
    flow, predictions, config, mutation
):
    mutation(predictions[0])
    with pytest.raises(ValueError):
        prediction_flow(flow, predictions, config)


def test_source_flow_is_a_strict_outcome_free_table(tmp_path, flow):
    path = tmp_path / "source.jsonl"
    path.write_text("\n".join(map(json.dumps, flow)))
    assert len(read_source_flow(path)) == 5
    flow[0]["future_fvc_ml"] = 2100
    path.write_text("\n".join(map(json.dumps, flow)))
    with pytest.raises(ValueError, match="Unexpected field"):
        read_source_flow(path)


def test_exposed_eligible_without_snapshot_is_also_rejected(tmp_path, monkeypatch):
    module = cli()
    monkeypatch.setattr(module, "exposed_ids", lambda _: {"OLD"})
    with pytest.raises(ValueError, match="previously exposed"):
        module.verify_flow_independence([flow_row("OLD", unavailable="missing_input")])
    module.verify_flow_independence([flow_row("OLD", eligible=False)])


def bank_fixture(tmp_path):
    array = tmp_path / "vector.npy"
    np.save(array, np.asarray([1, 2], dtype=np.float32))
    spec = {
        "encoder_revision": "fixed",
        "path": "vector.npy",
        "sha256": file_sha(array),
    }
    manifest = {
        "patient_id": "A",
        "source_volume_sha256": "a" * 64,
        "encoders": {"CT": spec},
    }
    path = tmp_path / "features.json"
    path.write_text(json.dumps(manifest))
    metadata = {
        "feature_dimensions": {"CT": 2, "text": 2, "unused": 3},
        "encoder_revisions": {"CT": "fixed", "text": "fixed", "unused": "fixed"},
    }
    row = {"patient_id": "A", "ct": {"source_volume_sha256": "a" * 64}}
    return path, manifest, metadata, row


def test_missing_bank_is_counted_while_available_banks_are_retained(tmp_path):
    path, _, metadata, row = bank_fixture(tmp_path)
    banks, status, receipt = cli().load_banks(path, row, metadata, {"CT", "text"})
    assert banks["CT"].tolist() == [[1, 2]]
    assert status["text"] == "feature_bank_not_supplied"
    assert receipt["available"]
    path.unlink()
    banks, status, receipt = cli().load_banks(path, row, metadata, {"CT", "text"})
    assert not banks and not receipt["available"]
    assert set(status.values()) == {"feature_manifest_missing"}


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(patient_id="OTHER"),
        lambda r: r.update(source_volume_sha256="b" * 64),
        lambda r: r["encoders"]["CT"].update(encoder_revision="wrong"),
        lambda r: r["encoders"]["CT"].update(sha256="0" * 64),
    ],
)
def test_identity_and_checksum_errors_are_fatal_not_scored_as_missing_inputs(
    tmp_path, mutation
):
    path, manifest, metadata, row = bank_fixture(tmp_path)
    mutation(manifest)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        cli().load_banks(path, row, metadata, {"CT"})


def test_unused_feature_files_are_never_opened(tmp_path):
    path, manifest, metadata, row = bank_fixture(tmp_path)
    manifest["encoders"]["unused"] = {
        "path": "sealed_or_unavailable.npy",
        "encoder_revision": "wrong",
        "sha256": "wrong",
    }
    path.write_text(json.dumps(manifest))
    banks, _, _ = cli().load_banks(path, row, metadata, {"CT"})
    assert set(banks) == {"CT"}


def test_tamper_rejection_precedes_any_outcome_read(tmp_path):
    receipt = tmp_path / "receipt.json"
    prediction = tmp_path / "predictions.json"
    prediction.write_text("forged")
    receipt.write_text(
        json.dumps(
            {
                "format_version": 2,
                "prediction_path": str(prediction),
                "prediction_sha256": "0" * 64,
            }
        )
    )
    with pytest.raises(ValueError, match="predictions changed"):
        cli().evaluate(
            SimpleNamespace(
                receipt=receipt,
                outcomes=tmp_path / "sealed_not_readable.jsonl",
                output=tmp_path / "results.json",
            )
        )


def test_outcome_before_landmark_rejected_for_unpredicted_patient(
    flow, outcomes, config
):
    rows = copy.deepcopy(outcomes)
    rows[-1].update(death_day=70, vital_status_at_target="dead")
    with pytest.raises(ValueError, match="landmark"):
        full_outcome_flow(flow, rows, config)
