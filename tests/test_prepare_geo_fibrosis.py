"""Clinical units, timing, missingness and patient identity in public GEO metadata."""

import copy
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_geo_fibrosis.py"
SPEC = importlib.util.spec_from_file_location("prepare_geo_fibrosis", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def sample(patient="1", visit="Baseline", fvc="2.5", pp="65"):
    chars = {
        "comet_id": patient,
        "follow-up time": visit,
        "fvc_raw": fvc,
        "fvc_pp": pp,
        "age": "65",
        "gender": "M",
        "smoker": "1",
        "fvc_decline_10": "1",
    }
    return {"sample_accession": f"GSM_{patient}_{visit}", "characteristics": chars}


def test_comet_liters_conversion_and_nominal_month_clock():
    records, audit = MODULE.prepare_comet([sample(), sample(visit="4mo", fvc="2.4")])
    record = records[0]
    assert record["baseline_fvc_ml"] == 2500
    assert record["targets"][0]["fvc_ml"] == 2400
    assert record["targets"][0]["week"] == pytest.approx(52 / 3)
    assert record["targets"][0]["elapsed_years"] == pytest.approx(1 / 3)
    assert record["ct_week"] is None and record["ct_available"] is False
    assert "not a CT" in record["timing_origin"]
    assert audit["eligible_longitudinal_patients"] == 1


def test_ever_smoking_not_falsely_mapped_to_former():
    records, _ = MODULE.prepare_comet([sample(), sample(visit="4mo")])
    assert (
        records[0]["baseline_smoking_status"]
        == "Ever smoked (current/former unspecified)"
    )
    assert records[0]["baseline_ever_smoker"] == 1


def test_missing_baseline_is_excluded_and_future_missing_not_fabricated():
    missing_base = sample("2", fvc="NA")
    missing_future = sample("1", visit="8mo", fvc="NA")
    records, audit = MODULE.prepare_comet(
        [sample(), sample(visit="4mo"), missing_future, missing_base]
    )
    assert len(records) == 1 and len(records[0]["targets"]) == 1
    assert audit["excluded_patients"][0]["source_patient_id"] == "2"
    assert len(audit["missing_future_fvc"]) == 1


def test_progression_flags_cannot_change_physiology_or_features():
    rows = [sample(), sample(visit="4mo", fvc="2.4")]
    first = MODULE.prepare_comet(rows)[0][0]
    changed = copy.deepcopy(rows)
    changed[0]["characteristics"]["fvc_decline_10"] = "0"
    second = MODULE.prepare_comet(changed)[0][0]
    first.pop("source_progression_labels_do_not_use_as_inputs")
    second.pop("source_progression_labels_do_not_use_as_inputs")
    assert first == second


def test_duplicate_patient_visit_requires_resolution():
    with pytest.raises(ValueError, match="Duplicate patient/visit"):
        MODULE.prepare_comet([sample(), sample()])


def test_imperial_transcriptome_followup_not_claimed_as_pft_followup():
    baseline = {
        "sample_accession": "GSM1",
        "title": "IPF_1001, Timepoint 0",
        "characteristics": {
            "disease state": "Idiopathic Pulmonary Fibrosis",
            "age (years)": "70",
            "gender": "male",
            "fvc": "65",
            "dlco": "40",
            "composite_end_point": "0",
            "survival (months)": "20",
        },
    }
    later = {
        "sample_accession": "GSM2",
        "title": "IPF_1001, Timepoint 1",
        "characteristics": {
            "disease state": "Idiopathic Pulmonary Fibrosis",
            "fvc": "NA",
        },
    }
    records, audit = MODULE.prepare_imperial([baseline, later])
    assert records[0]["released_serial_fvc"] is False
    assert records[0]["fvc_percent_predicted"] == 65
    assert "quarantined" in records[0]["label_status"]
    assert audit["composite_labels_released_for_training"] is False


def test_soft_export_rejects_expression_payload(tmp_path):
    path = tmp_path / "full.soft"
    path.write_text("^SERIES = GSE1\n!sample_table_begin\n")
    with pytest.raises(ValueError, match="brief SOFT"):
        MODULE.parse_soft(path)


def test_actual_release_has_73_longitudinal_patients_and_195_future_targets():
    path = MODULE.RAW / "GSE132607_family_brief.soft"
    if not path.exists():
        pytest.skip("Public GEO acquisition not present")
    rows = MODULE.parse_soft(path)
    records, audit = MODULE.prepare_comet(rows)
    assert len(rows) == 276
    assert len(records) == len({r["patient_id"] for r in records}) == 73
    assert audit["future_fvc_targets"] == 195
    assert {r["source_patient_id"] for r in audit["excluded_patients"]} == {"44", "65"}
    assert all(t["week"] > r["baseline_week"] for r in records for t in r["targets"])
