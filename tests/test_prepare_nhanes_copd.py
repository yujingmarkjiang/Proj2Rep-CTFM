"""Verify physiological target construction and pre/post measurement separation."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_nhanes_copd import (
    CYCLES,
    FEATURE_COLUMNS,
    TABLE_COLUMNS,
    exclusion_reason,
    join_tables,
    make_record,
    number,
    protocol,
    smoking_status,
    validate_xpt,
)


def eligible_row():
    return {
        "SEQN": 10001,
        "RIDAGEYR": 55,
        "RIAGENDR": 2,
        "RIDRETH1": 3,
        "WTMEC2YR": 1500.2,
        "SDMVSTRA": 110,
        "SDMVPSU": 2,
        "SPXNSTAT": 1,
        "SPXBSTAT": 1,
        "SPDBRONC": 1,
        "SPXNFVC": 3000,
        "SPXNFEV1": 1900,
        "SPXNPEF": 5000,
        "SPXNF257": 1000,
        "SPXNQFVC": "A",
        "SPXNQFV1": "B",
        "SPXBFVC": 3000,
        "SPXBFEV1": 2000,
        "SPXBQFVC": "B",
        "SPXBQFV1": "A",
        "SMQ020": 1,
        "SMQ040": 3,
        "BMXHT": 160.5,
        "BMXBMI": 24.5,
    }


def test_post_bronchodilator_defines_target_and_features_stay_pre_only():
    row = eligible_row()
    positive = make_record(row, CYCLES[0])
    altered = deepcopy(row)
    altered["SPXBFEV1"] = 2400
    altered["SPXBQFVC"] = "A"
    negative = make_record(altered, CYCLES[0])
    assert positive["label"] == 1 and negative["label"] == 0
    assert positive["features"] == negative["features"]
    assert set(positive["features"]) == set(FEATURE_COLUMNS)
    assert not any("post" in key for key in positive["features"])
    assert positive["features"]["pre_fev1_fvc"] == pytest.approx(1900 / 3000)
    assert positive["survey"]["mec_weight_2yr"] == 1500.2


def test_exact_fixed_ratio_threshold_is_not_obstruction():
    row = eligible_row()
    row["SPXBFEV1"] = 2100
    assert make_record(row, CYCLES[0])["label"] == 0


@pytest.mark.parametrize("field", ["SPXBFEV1", "SPXBFVC", "SPXBSTAT"])
def test_missing_post_measurements_are_excluded_and_never_negative(field):
    row = eligible_row()
    row[field] = float("nan")
    assert exclusion_reason(row) is not None
    with pytest.raises(ValueError, match="Ineligible"):
        make_record(row, CYCLES[0])


@pytest.mark.parametrize("field", ["SPXNQFVC", "SPXNQFV1", "SPXBQFVC", "SPXBQFV1"])
def test_all_four_fev1_fvc_quality_grades_must_meet_ab(field):
    row = eligible_row()
    row[field] = "C"
    assert "quality_below_AB" in exclusion_reason(row)


def test_selection_complete_exam_and_adult_age_are_required():
    for field, value in [
        ("SPDBRONC", 2),
        ("SPXNSTAT", 2),
        ("SPXBSTAT", 4),
        ("RIDAGEYR", 39),
    ]:
        row = eligible_row()
        row[field] = value
        assert exclusion_reason(row) is not None


def test_unknown_smoking_and_optional_measurements_do_not_drop_participant():
    row = eligible_row()
    row.update(SMQ020=9, SMQ040=float("nan"), BMXHT=float("nan"), BMXBMI=None)
    record = make_record(row, CYCLES[0])
    assert record["features"]["smoking_status"] == "unknown"
    assert record["features"]["height_cm"] is None
    assert record["features"]["bmi"] is None
    assert number(float("inf")) is None


def test_smoking_categories_follow_lifetime_and_current_questions():
    assert smoking_status(2, None) == "never"
    assert smoking_status(1, 1) == "current"
    assert smoking_status(1, 2) == "current"
    assert smoking_status(1, 3) == "former"
    assert smoking_status(7, 9) == "unknown"


def test_cycle_partitions_and_identifiers_stay_distinct():
    row = eligible_row()
    records = [make_record(row, cycle) for cycle in CYCLES]
    assert len({record["patient_id"] for record in records}) == 3
    assert [record["split"] for record in records] == ["train", "validation", "test"]
    assert protocol()["split_by_cycle"]["2011-2012"] == "test"
    assert not any(key in FEATURE_COLUMNS for key in ("label", "cycle", "patient_id"))


def test_html_success_response_is_not_accepted_as_sas(tmp_path):
    path = tmp_path / "SPX_E.xpt"
    path.write_text("<!DOCTYPE html><title>File not found</title>")
    with pytest.raises(ValueError, match="Not a SAS transport"):
        validate_xpt(path, "SPX")


def test_duplicate_join_key_cannot_duplicate_people():
    row = eligible_row()
    tables = {
        name: pd.DataFrame([{key: row[key] for key in keys}])
        for name, keys in TABLE_COLUMNS.items()
    }
    tables["SMQ"] = pd.concat([tables["SMQ"], tables["SMQ"]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        join_tables(tables)
