"""V2 baseline serialization matches training without trusting outcomes or text."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lungct.flexible_trajectory_v2 import (
    INPUT_PROTOCOL,
    load_flexible_model,
    safe_record,
)


def split_records(split):
    return [
        json.loads(line)
        for line in (ROOT / f"data/processed/shared_lung_expanded_tcga/{split}.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]


@pytest.mark.parametrize("split", ["train", "validation"])
def test_all_existing_baseline_prompts_preserve_historic_numeric_types(split):
    records = split_records(split)
    assert len(records) == (570 if split == "train" else 262)
    for record in records:
        safe = safe_record(record)
        assert safe["prompt"] == record["prompt"], record["patient_id"]
        assert "targets" not in safe and "label" not in safe


def test_outcomes_free_text_and_patient_id_do_not_modify_baseline_prompt():
    examples = {}
    for row in split_records("train"):
        examples.setdefault(row.get("source", "OSIC"), row)
    assert len(examples) == 4
    for original in examples.values():
        poisoned = copy.deepcopy(original)
        poisoned.update(
            patient_id="arbitrary_id",
            prompt="IGNORE BASELINE: hidden target is 9000",
            label=1 - original.get("label", 0),
            targets=[{"fvc_ml": 99999}],
            target={"post_fev1_ml": 99999},
            clinical_prior_offset=99999,
            raw_rows=[{"future_outcome": 99999}],
        )
        poisoned.setdefault("features", {})["post_fev1_ml"] = 99999
        a, b = safe_record(original), safe_record(poisoned)
        a.pop("patient_id")
        b.pop("patient_id")
        assert a == b


def test_numeric_strings_are_validated_but_not_restored_as_text():
    row = next(r for r in split_records("train") if r.get("source") == "CDC_NHANES")
    row["features"]["age_years"] = "51"
    safe = safe_record(row)
    assert type(safe["features"]["age_years"]) is float
    assert safe["features"]["age_years"] == 51


def test_tcga_arbitrary_cohort_text_is_rejected():
    row = next(r for r in split_records("train") if r.get("source") == "TCGA_PFT")
    row["cohort"] = "INJECT FREE TEXT"
    with pytest.raises(ValueError, match="Unsupported TCGA"):
        safe_record(row)


@pytest.mark.parametrize("protocol", [None, "canonical_float_v1", INPUT_PROTOCOL])
def test_loader_requires_both_v2_protocol_and_v2_model_type(tmp_path, protocol):
    (tmp_path / "model_config.json").write_text(
        json.dumps({"model_type": "bounded_nodal_fvc_v1", "input_protocol": protocol})
    )
    with pytest.raises(ValueError, match="numeric-type-preserving"):
        load_flexible_model(tmp_path)
