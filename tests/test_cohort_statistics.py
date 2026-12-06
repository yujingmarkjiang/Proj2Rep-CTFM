"""Denominator and missing-data safeguards for the source census."""

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/summarize_cohorts.py"
SPEC = importlib.util.spec_from_file_location("cohort_census", MODULE_PATH)
census = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(census)


def test_repeated_records_are_not_independent_patients():
    result = census.identity_summary(
        [{"patient_id": "a"}, {"patient_id": "a"}, {"patient_id": "b"}, {}]
    )
    assert result == {
        "rows": 4,
        "unique_patient_keys": 2,
        "missing_identity_rows": 1,
        "repeated_identity_rows": 1,
    }


def test_unknown_identity_count_is_not_zero():
    assert census.identity_summary([{}])["unique_patient_keys"] is None


def test_zero_is_observed_and_nonfinite_values_are_missing():
    result = census.numeric_summary([0, None, float("nan"), float("inf")])
    assert result["n"] == 1
    assert result["missing"] == 3
    assert result["mean"] == 0
    assert census.numeric_summary([None])["mean"] is None
    assert census.categorical_summary([0, None])["counts"] == {"0": 1}


def test_visits_and_series_do_not_increase_patient_denominator():
    rows = [
        {
            "PatientID": "a",
            "StudyInstanceUID": "visit1",
            "SeriesInstanceUID": "s1",
            "instanceCount": "12",
        },
        {
            "PatientID": "a",
            "StudyInstanceUID": "visit1",
            "SeriesInstanceUID": "s2",
            "instanceCount": "13",
        },
        {
            "PatientID": "a",
            "StudyInstanceUID": "visit2",
            "SeriesInstanceUID": "s3",
            "instanceCount": "14",
        },
    ]
    result = census.aggregate_imaging(rows)
    assert result["patients"] == 1
    assert result["studies"] == 2
    assert result["series"] == 3
    assert result["selected_instances"] == 39
    assert result["age_years"]["mean"] is None


def test_holdout_counting_does_not_parse_outcomes(tmp_path, monkeypatch):
    path = tmp_path / "historical.jsonl"
    path.write_text('{"forbidden_outcome": 1}\n\nnot even JSON\n')

    def forbidden(*args, **kwargs):
        pytest.fail("Holdout line counting must not deserialize rows")

    monkeypatch.setattr(census.json, "loads", forbidden)
    sources = census.Sources(tmp_path)
    assert sources.count_lines_only("historical.jsonl") == 2
    assert sources.receipts["historical.jsonl"]["sha256"]
