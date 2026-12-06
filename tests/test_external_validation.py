"""Leakage, identity, time and denominator invariants for external evaluation."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lungct.external_validation import (
    baseline_record,
    make_artifact_lock,
    paired_metrics,
    read_snapshots,
    select_outcome,
    snapshot_summary,
    verify_artifact_lock,
    write_new_json,
)


@pytest.fixture
def config():
    return {
        "history_count": 2,
        "forecast_days": 182,
        "outcome_window_days": 28,
        "maximum_days_after_initial_assessment": 364,
        "baseline_ct_pft_maximum_gap_days": 90,
        "arms": {"CT": "unused", "text": "unused"},
        "primary_arm": "CT",
        "reference_arm": "text",
        "bootstrap_seed": 14,
        "bootstrap_repetitions": 100,
    }


@pytest.fixture
def snapshot():
    return {
        "patient_id": "EXTERNAL_001",
        "cohort_id": "EXTERNAL",
        "site_id": "A",
        "diagnosis": "IPF",
        "diagnosis_available_day": -7,
        "alive_with_native_lungs_at_assessment": True,
        "baseline": {
            "pft_day": -7,
            "available_day": -5,
            "fvc_ml": 2500,
            "fvc_percent_predicted": 70,
            "age_years": 65,
            "sex": "Male",
            "smoking_status": "Ex-smoker",
        },
        "ct": {
            "acquisition_day": 0,
            "available_day": 2,
            "quality_accepted": True,
            "source_volume_sha256": "a" * 64,
        },
        "history": [
            {"day": 40, "available_day": 41, "fvc_ml": 2450},
            {"day": 80, "available_day": 83, "fvc_ml": 2400},
        ],
        "assessment_day": 83,
        "feature_manifest": "features.json",
    }


def load(tmp_path, row, config, forbidden=()):
    path = tmp_path / "snapshot.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return read_snapshots(path, config, forbidden)


def test_original_baseline_clock_and_availability_preserved(tmp_path, snapshot, config):
    rows = load(tmp_path, snapshot, config)
    mapped = baseline_record(rows[0])
    assert mapped["baseline_week"] == -1
    assert mapped["landmark_week"] == 2 / 7
    assert mapped["baseline_fvc_ml"] == 2500
    assert mapped["baseline_week"] != snapshot["assessment_day"] / 7
    assert snapshot_summary(rows)["future_fvc_values_read"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("targets", [{"fvc_ml": 999999}]),
        ("prompt", "future disease"),
        ("label", 1),
        ("outcomes", []),
    ],
)
def test_future_outcome_and_free_text_injection_rejected(
    tmp_path, snapshot, config, field, value
):
    snapshot[field] = value
    with pytest.raises(ValueError, match="Unexpected"):
        load(tmp_path, snapshot, config)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["baseline"].update(age_years=7),
        lambda r: r.update(diagnosis="COPD"),
        lambda r: r.update(diagnosis_available_day=100),
        lambda r: r.update(alive_with_native_lungs_at_assessment=False),
        lambda r: r["history"][0].update(available_day=90),
        lambda r: r["history"][0].update(day=0),
        lambda r: r["history"][1].update(day=40),
        lambda r: r["baseline"].update(fvc_ml=float("nan")),
        lambda r: r["baseline"].update(fvc_ml=True),
        lambda r: r["ct"].update(quality_accepted=False),
        lambda r: r["history"].append(
            {"day": 120, "available_day": 121, "fvc_ml": 2300}
        ),
    ],
)
def test_ineligible_or_future_history_rejected(tmp_path, snapshot, config, mutation):
    mutation(snapshot)
    with pytest.raises((ValueError, TypeError)):
        load(tmp_path, snapshot, config)


def test_known_exposed_identity_and_duplicate_volume_rejected(
    tmp_path, snapshot, config
):
    with pytest.raises(ValueError, match="previously exposed"):
        load(tmp_path, snapshot, config, [snapshot["patient_id"]])
    other = copy.deepcopy(snapshot)
    other["patient_id"] = "EXTERNAL_002"
    path = tmp_path / "two.jsonl"
    path.write_text("\n".join(map(json.dumps, [snapshot, other])))
    with pytest.raises(ValueError, match="Identical CT"):
        read_snapshots(path, config)


def test_nominal_horizon_uses_initial_availability_not_baseline_date(
    tmp_path, snapshot, config
):
    snapshot["history"][1].update(day=180, available_day=184)
    snapshot["assessment_day"] = 184
    
    assert load(tmp_path, snapshot, config)
    snapshot["history"][1].update(day=182, available_day=185)
    snapshot["assessment_day"] = 185
    with pytest.raises(ValueError, match="52-week"):
        load(tmp_path, snapshot, config)


def test_lock_automatically_contains_protocol_and_detects_drift(tmp_path):
    protocol = tmp_path / "protocol.json"
    model = tmp_path / "weights.bin"
    protocol.write_text('{"fixed": true}')
    model.write_bytes(b"original")
    lock = make_artifact_lock(tmp_path, [model], protocol)
    verify_artifact_lock(tmp_path, lock)
    assert len(lock["files"]) == 2
    protocol.write_text('{"fixed": false}')
    with pytest.raises(ValueError, match="changed"):
        verify_artifact_lock(tmp_path, lock)


def outcome(patient="P", measurements=None, **kwargs):
    row = {
        "patient_id": patient,
        "measurements": measurements or [],
        "death_day": None,
        "transplant_day": None,
        "last_contact_day": 500,
        "missing_reason": None,
        "vital_status_at_target": "alive",
        "lung_status_at_target": "native",
        **kwargs,
    }
    if row["death_day"] is not None and row["death_day"] <= 262:
        row["vital_status_at_target"] = "dead"
    if row["transplant_day"] is not None and row["transplant_day"] <= 262:
        row["lung_status_at_target"] = "transplanted"
    return row


def forecast(patient="P", **kwargs):
    return {
        "patient_id": patient,
        "site_id": "A",
        "assessment_day": 80,
        "target_day": 262,
        "predictions_ml": {"CT": 2400, "text": 2500, "latest_fvc": 2550},
        **kwargs,
    }


def test_nearest_outcome_tie_earlier_and_terminal_event_separation():
    row = outcome(
        measurements=[{"day": 252, "fvc_ml": 2400}, {"day": 272, "fvc_ml": 2300}]
    )
    chosen, status = select_outcome(row, 262, 28)
    assert status == "observed" and chosen["day"] == 252
    row["measurements"] = [{"day": 252, "fvc_ml": 2400}]
    row["death_day"] = 260
    row["vital_status_at_target"] = "dead"
    assert select_outcome(row, 262, 28) == (None, "death_before_nominal_target")
    row["death_day"], row["transplant_day"] = None, 260
    row["vital_status_at_target"], row["lung_status_at_target"] = (
        "alive",
        "transplanted",
    )
    assert select_outcome(row, 262, 28) == (None, "transplant_before_nominal_target")


def test_incomplete_outcome_panel_is_error_not_silent_complete_case_drop(config):
    with pytest.raises(ValueError, match="Every forecast"):
        paired_metrics([forecast()], [], config)


def test_unknown_survival_is_not_confirmed_alive(config):
    row = outcome(
        measurements=[{"day": 250, "fvc_ml": 2400}], vital_status_at_target="unknown"
    )
    result = paired_metrics([forecast()], [row], config)
    assert result["evaluable_patients"] == 0
    assert result["outcome_flow"] == {"unknown_vital_or_transplant_status_at_target": 1}


@pytest.mark.parametrize(
    "event,status",
    [
        ("death_day", "vital_status_at_target"),
        ("transplant_day", "lung_status_at_target"),
    ],
)
def test_known_after_target_event_cannot_be_called_before_target(event, status):
    row = outcome(
        **{event: 300, status: "dead" if event == "death_day" else "transplanted"}
    )
    with pytest.raises(ValueError, match="after target"):
        select_outcome(row, 262, 28)


def test_missing_death_and_transplant_retained_in_denominator(config):
    forecasts = [forecast(patient) for patient in ["P", "M", "D", "T"]]
    actuals = [
        outcome("P", [{"day": 262, "fvc_ml": 2420}]),
        outcome("M", last_contact_day=80, missing_reason="lost_followup"),
        outcome("D", death_day=200),
        outcome("T", transplant_day=200),
    ]
    result = paired_metrics(forecasts, actuals, config)
    assert result["forecast_patients"] == 4
    assert result["evaluable_patients"] == 1
    assert result["outcome_flow"] == {
        "observed": 1,
        "no_fvc_in_target_window": 1,
        "death_before_nominal_target": 1,
        "transplant_before_nominal_target": 1,
    }
    assert result["primary_paired_delta_mae_ml"] == -60
    assert result["primary_95_percentile_ci_ml"] is None


@pytest.mark.parametrize(
    "field,value", [("death_day", 80), ("transplant_day", 70), ("last_contact_day", 79)]
)
def test_pre_landmark_event_inconsistency_rejected(config, field, value):
    with pytest.raises(ValueError, match="landmark"):
        paired_metrics([forecast()], [outcome(**{field: value})], config)


def test_one_patient_one_vote_and_reproducible_paired_intervals(config):
    predictions = [forecast("P"), forecast("Q", site_id="B")]
    actuals = [
        outcome("P", [{"day": 262, "fvc_ml": 2400}]),
        outcome(
            "Q",
            [
                {"day": 260, "fvc_ml": 2500},
                {"day": 262, "fvc_ml": 2500},
                {"day": 264, "fvc_ml": 2500},
            ],
        ),
    ]
    a, b = (
        paired_metrics(predictions, actuals, config),
        paired_metrics(predictions, actuals, config),
    )
    assert a == b
    assert a["evaluable_patients"] == 2
    assert a["primary_paired_delta_mae_ml"] == 0
    assert a["primary_95_percentile_ci_ml"] is None
    assert a["bootstrap_information"]["all_sites_singleton"]
    assert a["equivalence_established"] is False


def test_receipt_output_cannot_overwrite(tmp_path):
    path = tmp_path / "receipt.json"
    write_new_json(path, {"sha256": "original"})
    with pytest.raises(FileExistsError):
        write_new_json(path, {"sha256": "replacement"})


def cli_module():
    path = Path(__file__).resolve().parents[1] / "scripts/external_validation.py"
    spec = importlib.util.spec_from_file_location("external_validation_cli_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identity_firewall_never_discovers_external_outcomes(tmp_path):
    cli = cli_module()
    ledger = tmp_path / "metadata/development_exposure_ids_v1.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"format_version": 1, "patient_ids": ["OLD"]}))
    sealed = tmp_path / "data/processed/new_external/outcomes.jsonl"
    sealed.parent.mkdir(parents=True)
    sealed.write_text("This is sealed and must not be JSON-decoded")
    assert cli.exposed_ids(tmp_path) == {"OLD"}


def test_tampered_predictions_rejected_before_opening_outcomes(tmp_path):
    cli = cli_module()
    prediction = tmp_path / "predictions.json"
    prediction.write_text('{"forged": true}')
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps({"prediction_path": str(prediction), "prediction_sha256": "0" * 64})
    )
    with pytest.raises(ValueError, match="predictions changed"):
        cli.evaluate(
            SimpleNamespace(
                receipt=receipt,
                outcomes=tmp_path / "not_accessible_sealed_outcomes.jsonl",
                output=tmp_path / "result.json",
            )
        )
