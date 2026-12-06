"""Strict source-unit and target-separation checks for public TCGA physiology."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_tcga_pft import (
    POST_FEV1,
    POST_RATIO,
    PRE_FEV1,
    PRE_RATIO,
    percent_status,
    prepare_record,
)


@pytest.mark.parametrize(
    "raw", ["0", "-1", "0.72", "1", "2.04", "4", "5", "101", "nan", "[Not Available]"]
)
def test_ambiguous_or_invalid_percent_is_not_repaired(raw):
    value, status = percent_status(raw)
    assert value is None
    assert status != "valid_percent_strict"


def example():
    return {
        "PATIENT_ID": "TCGA-XX-0001",
        "AGE": "66",
        "SEX": "Female",
        "SMOKING_PACK_YEARS": "50",
        "TOBACCO_SMOKING_HISTORY_INDICATOR": "2",
        PRE_RATIO: "68",
        POST_RATIO: "66",
        PRE_FEV1: "64",
        POST_FEV1: "72",
    }


def test_verified_percent_converts_once_and_never_becomes_fvc_volume():
    record = prepare_record(example(), "luad_tcga")
    assert record["features"]["pre_fev1_fvc"] == 0.68
    assert record["target"]["post_fev1_fvc"] == 0.66
    assert record["label"] == 1
    assert record["features"]["pre_fev1_ml"] is None
    assert record["features"]["pre_fvc_ml"] is None
    assert record["features"]["pre_fev1_percent_predicted"] == 64


def test_post_values_never_enter_predictor_fields():
    row = example()
    before = prepare_record(row, "luad_tcga")
    row.update({POST_RATIO: "80", POST_FEV1: "99"})
    after = prepare_record(row, "luad_tcga")
    assert before["features"] == after["features"]
    assert before["label"] == 1 and after["label"] == 0


def test_missing_or_invalid_post_test_is_not_a_negative_label():
    row = example()
    row[POST_RATIO] = "[Not Evaluated]"
    record = prepare_record(row, "lusc_tcga")
    assert record["label"] is None
    assert not record["eligible_post_ratio"]


def test_exact_threshold_and_unknown_demographics_remain_explicit():
    row = example()
    row.update(
        {
            POST_RATIO: "70",
            "SEX": "Unknown",
            "TOBACCO_SMOKING_HISTORY_INDICATOR": "[Not Available]",
        }
    )
    record = prepare_record(row, "lusc_tcga")
    assert record["label"] == 0
    assert record["features"]["female"] is None
    assert record["features"]["smoking_status"] == "unknown"
    assert record["quality"]["ct_pft_timing_verified"] is False
