"""Expanded cohort inputs preserve units, missing categories and target isolation."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_fusion import NUMERIC_NAMES, numeric_vector, prepare_fusion_record
from lungct.expanded_inputs import (
    comet_prompt,
    expanded_numeric_vector,
    prepare_expanded_record,
    tcga_prompt,
)


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text]}


@pytest.fixture
def source():
    folder = ROOT / "checkpoints/shared_lung_continued_fusion_lora/best"
    if not (folder / "clinical_numeric_state.json").exists():
        pytest.skip("Existing local source checkpoint not present")
    return SimpleNamespace(
        numeric_state=json.loads((folder / "clinical_numeric_state.json").read_text()),
        clinical_prior_config=json.loads((folder / "clinical_priors.json").read_text()),
    )


@pytest.fixture
def comet():
    path = ROOT / "data/processed/geo_fibrosis_clinical/comet_longitudinal_fvc.jsonl"
    if not path.exists():
        pytest.skip("Public COMET metadata not acquired")
    return next(
        json.loads(line)
        for line in path.read_text().splitlines()
        if json.loads(line)["baseline_ever_smoker"] == 1
    )


def test_unknown_current_former_smoking_remains_missing(source, comet):
    state_before = copy.deepcopy(source.numeric_state)
    x = expanded_numeric_vector(comet, source.numeric_state)
    assert x.shape == (32,) and np.isfinite(x).all()
    assert x[15 + NUMERIC_NAMES.index("smoking_never")] == 0
    assert x[15 + NUMERIC_NAMES.index("smoking_former")] == 1
    assert x[15 + NUMERIC_NAMES.index("smoking_current")] == 1
    assert source.numeric_state == state_before
    assert x[-2:].tolist() == [1, 0]


def test_never_smoking_is_complete_category(source, comet):
    record = {**comet, "baseline_ever_smoker": 0}
    x = expanded_numeric_vector(record, source.numeric_state)
    assert all(
        x[15 + NUMERIC_NAMES.index(k)] == 0
        for k in ["smoking_never", "smoking_former", "smoking_current"]
    )
    assert "never smoked" in comet_prompt(record)


def test_future_progression_and_identifiers_cannot_enter_features(source, comet):
    baseline = prepare_expanded_record(comet, Tokenizer(), root=ROOT, model=source)
    changed = copy.deepcopy(comet)
    changed.update(
        patient_id="different_person_id",
        targets=[{"fvc_ml": 999999}],
        source_progression_labels_do_not_use_as_inputs={"fvc_decline_10": "999"},
    )
    later = prepare_expanded_record(changed, Tokenizer(), root=ROOT, model=source)
    assert baseline["input_ids"] == later["input_ids"]
    np.testing.assert_array_equal(
        baseline["numeric_features"], later["numeric_features"]
    )
    assert baseline["fibrosis_prior"] == later["fibrosis_prior"]
    assert baseline["ct_present"] is False and not baseline["ct_features"].any()


def test_comet_prompt_uses_clinical_baseline_without_imaginary_ct(source, comet):
    prompt = comet_prompt(comet)
    assert "No CT image is available" in prompt
    assert "not relative to a CT scan" in prompt
    assert "Clinical assessment is the baseline visit" in prompt
    assert "current versus former smoking is not released" in prompt
    encoded = prepare_expanded_record(comet, Tokenizer(), root=ROOT, model=source)
    assert np.isfinite(encoded["fibrosis_prior"])


def test_existing_records_delegate_exactly_to_old_inputs(source):
    path = ROOT / "data/processed/shared_lung_v1/train.jsonl"
    record = next(
        json.loads(line)
        for line in path.read_text().splitlines()
        if json.loads(line)["task"] == "copd"
    )
    np.testing.assert_array_equal(
        expanded_numeric_vector(record, source.numeric_state),
        numeric_vector(record, source.numeric_state),
    )
    old = prepare_fusion_record(record, Tokenizer(), root=ROOT, model=source)
    expanded = prepare_expanded_record(record, Tokenizer(), root=ROOT, model=source)
    for key in old:
        if isinstance(old[key], np.ndarray):
            np.testing.assert_array_equal(old[key], expanded[key])
        else:
            assert old[key] == expanded[key]


def test_actual_expansion_preserves_original_validation_and_train_prefix():
    folder = ROOT / "data/processed/shared_lung_expanded"
    if not (folder / "train.jsonl").exists():
        pytest.skip("Expanded preparation not run")
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    train, val = read(folder / "train.jsonl"), read(folder / "validation.jsonl")
    old_train = read(ROOT / "data/processed/shared_lung_v1/train.jsonl")
    old_val = read(ROOT / "data/processed/shared_lung_v1/validation.jsonl")
    assert len(train) == 391 and len(val) == 262
    assert train[: len(old_train)] == old_train and val == old_val
    assert not {r["patient_id"] for r in train} & {r["patient_id"] for r in val}
    assert len({r["patient_id"] for r in train}) == len(train)
    assert all(
        r["split"] == "train" and r["features_path"] is None
        for r in train[len(old_train) :]
    )


@pytest.fixture
def tcga():
    path = ROOT / "data/processed/tcga_pft_clinical/pft_records.jsonl"
    if not path.exists():
        pytest.skip("Public TCGA clinical acquisition not present")
    return json.loads(path.read_text().splitlines()[0])


def test_tcga_post_values_and_labels_cannot_leak_into_inputs(source, tcga):
    first = prepare_expanded_record(tcga, Tokenizer(), root=ROOT, model=source)
    changed = copy.deepcopy(tcga)
    changed.update(
        label=1 - tcga["label"],
        target={"post_fev1_fvc": 0.999},
        raw_pft={"FEV1_FVC_RATIO_POSTBRONCHOLIATOR": "99.9"},
    )
    last = prepare_expanded_record(changed, Tokenizer(), root=ROOT, model=source)
    assert first["input_ids"] == last["input_ids"]
    assert first["copd_prior"] == last["copd_prior"]
    np.testing.assert_array_equal(first["numeric_features"], last["numeric_features"])
    assert np.isfinite(first["copd_prior"])


def test_tcga_missing_absolute_volumes_stay_missing(source, tcga):
    x = expanded_numeric_vector(tcga, source.numeric_state)
    assert x[15 + NUMERIC_NAMES.index("fvc_ml")] == 1
    assert x[15 + NUMERIC_NAMES.index("fev1_ml")] == 1
    assert "lung-cancer" in tcga_prompt(tcga)
    assert "Absolute FEV1 and FVC volumes are not released" in tcga_prompt(tcga)
    assert "No CT image" in tcga_prompt(tcga)
    np.testing.assert_array_equal(x, numeric_vector(tcga, source.numeric_state))


def test_tcga_expansion_adds179_unique_training_patients_only():
    folder = ROOT / "data/processed/shared_lung_expanded_tcga"
    if not (folder / "train.jsonl").exists():
        pytest.skip("TCGA expansion not generated")

    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    train, validation = read(folder / "train.jsonl"), read(folder / "validation.jsonl")
    previous = read(ROOT / "data/processed/shared_lung_expanded/train.jsonl")
    assert len(train) == len({r["patient_id"] for r in train}) == 570
    assert train[:391] == previous
    assert len(train[391:]) == 179
    assert all(
        r["source"] == "TCGA_PFT" and r["task"] == "copd" and r["split"] == "train"
        for r in train[391:]
    )
    assert validation == read(ROOT / "data/processed/shared_lung_v1/validation.jsonl")
    assert not {r["patient_id"] for r in train} & {r["patient_id"] for r in validation}
