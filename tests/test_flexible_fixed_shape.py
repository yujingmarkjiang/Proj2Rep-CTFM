"""Canonical frozen-encoder layout and safe versioned cache contracts."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from test_flexible_trajectory import TinyTokenizer, expanded_records, parent_model

from lungct import flexible_trajectory_v3 as fixed
from lungct.flexible_trajectory import FlexibleTrajectoryModel


@pytest.fixture
def model():
    return FlexibleTrajectoryModel(parent_model(), curve_hidden=8)


def assert_equal_encoding(first, second):
    for key in ("features", "query_hidden", "numeric_features"):
        np.testing.assert_array_equal(first[key], second[key])
    for key in ("task", "base_slope", "copd_logit", "ct_present_used"):
        assert first[key] == second[key]


def test_all_parent_calls_have_fixed_batch_and_text_width(model):
    records = []
    for index in range(11):
        row = copy.deepcopy(expanded_records()[index % 4])
        row["patient_id"] = f"case_{index}"
        records.append(row)
    calls = []

    def inspect(_module, _args, kwargs):
        calls.append({key: value.detach().clone() for key, value in kwargs.items()})

    hook = model.parent.register_forward_pre_hook(inspect, with_kwargs=True)
    try:
        encoded = fixed.encode_curve_records(model, TinyTokenizer(), records)
    finally:
        hook.remove()
    assert len(calls) == 2
    assert [row["patient_id"] for row in encoded] == [
        row["patient_id"] for row in records
    ]
    for call in calls:
        assert call["input_ids"].shape == (8, 256)
        assert call["attention_mask"].shape == (8, 256)
        assert call["numeric_features"].shape == (8, 32)
        assert call["ct_present"].shape == (8,)
        
        assert not (torch.diff(call["attention_mask"], dim=1) > 0).any()
        assert (call["input_ids"][~call["attention_mask"].bool()] == 0).all()
    last = calls[-1]
    for value in last.values():
        for row in range(3, 8):
            torch.testing.assert_close(value[row], value[2], rtol=0, atol=0)
    assert not model.parent.training
    assert not any(parameter.grad is not None for parameter in model.parent.parameters())


def test_partial_batch_duplicates_are_discarded_and_empty_input_does_not_run(model):
    records = expanded_records()[:3]
    result = fixed.encode_curve_records(model, TinyTokenizer(), records)
    assert len(result) == 3
    assert [row["patient_id"] for row in result] == [row["patient_id"] for row in records]
    assert fixed.encode_curve_records(model, TinyTokenizer(), []) == []
    assert all(np.isfinite(row["features"]).all() for row in result)


def test_same_patient_encoding_is_independent_of_neighbors_and_batch_position(model):
    patient = expanded_records()[0]
    alone = fixed.encode_curve_records(model, TinyTokenizer(), [patient])[0]
    neighbors = [copy.deepcopy(expanded_records()[index % 4]) for index in range(7)]
    neighbors[1]["baseline_age"] = 78
    neighbors[2]["baseline_percent"] = 51.25
    for position in (0, 3, 7):
        batch = neighbors[:position] + [patient] + neighbors[position:]
        actual = fixed.encode_curve_records(model, TinyTokenizer(), batch)[position]
        assert_equal_encoding(alone, actual)
    
    partial = fixed.encode_curve_records(
        model, TinyTokenizer(), neighbors + [neighbors[0], patient]
    )[-1]
    assert_equal_encoding(alone, partial)


def test_no_future_fields_supplied_prompt_priors_or_ids_enter_fixed_encoding(model):
    records = expanded_records()
    before = fixed.encode_curve_records(model, TinyTokenizer(), records)
    poisoned = copy.deepcopy(records)
    for row in poisoned:
        row.update(
            patient_id="renamed_" + row["patient_id"],
            prompt="future outcome9999 " * 1000,
            label=9999,
            targets=[{"week": 9999, "fvc_ml": -9999}],
            target={"post_fev1_fvc": -9999},
            fibrosis_prior=9999,
            copd_prior=-9999,
            numeric_features=[9999] * 32,
        )
    after = fixed.encode_curve_records(model, TinyTokenizer(), poisoned)
    for first, second in zip(before, after, strict=True):
        assert_equal_encoding(first, second)
        assert not {"label", "target", "targets", "prompt"} & second.keys()


@pytest.mark.parametrize(
    "arguments",
    [
        {"batch_size": 0},
        {"batch_size": 1},
        {"batch_size": 4},
        {"batch_size": 16},
        {"max_tokens": 0},
        {"max_tokens": 128},
        {"max_tokens": 255},
        {"max_tokens": 512},
    ],
)
def test_noncanonical_batch_or_token_budget_rejected_before_encoding(model, arguments):
    with pytest.raises(ValueError, match="canonical batch_size=8 and max_tokens=256"):
        fixed.encode_curve_records(model, TinyTokenizer(), [], **arguments)


def test_missing_pad_token_uses_masked_eos_padding(model):
    class EosPaddingTokenizer(TinyTokenizer):
        pad_token_id = None

    calls = []

    def inspect(_module, _args, kwargs):
        calls.append((kwargs["input_ids"].clone(), kwargs["attention_mask"].clone()))

    hook = model.parent.register_forward_pre_hook(inspect, with_kwargs=True)
    try:
        actual = fixed.encode_curve_records(
            model, EosPaddingTokenizer(), expanded_records()[:1]
        )[0]
    finally:
        hook.remove()
    tokens, mask = calls[0]
    assert tokens.shape == (8, 256)
    assert (tokens[~mask.bool()] == EosPaddingTokenizer.eos_token_id).all()
    assert np.isfinite(actual["features"]).all()


def test_oversized_tokenizer_output_is_rejected_before_parent_forward(model):
    class InvalidTokenizer(TinyTokenizer):
        def __call__(self, text, max_length=256, **kwargs):
            return {"input_ids": [1] * (max_length + 1)}

    with pytest.raises(ValueError, match="exceeded canonical256-token layout"):
        fixed.encode_curve_records(model, InvalidTokenizer(), expanded_records()[:1])


def valid_v3_config():
    module = Path(fixed.__file__)
    return {
        "model_type": "bounded_nodal_fvc_v3",
        "input_protocol": fixed.INPUT_PROTOCOL,
        "encoding_layout": fixed.ENCODING_LAYOUT,
        "input_protocol_source_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
        "input_intake_source_sha256": hashlib.sha256(
            module.with_name("flexible_trajectory_v2.py").read_bytes()
        ).hexdigest(),
    }


def test_v3_loader_rejects_v2_before_loading_weights(tmp_path, monkeypatch):
    config = {
        "model_type": "bounded_nodal_fvc_v2",
        "input_protocol": "validated_numeric_type_preserving_v2",
    }
    (tmp_path / "model_config.json").write_text(json.dumps(config))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("V2 weights must not be loaded by V3")

    monkeypatch.setattr(fixed, "load_flexible_model_v1", forbidden)
    with pytest.raises(ValueError, match="fixed-B8/T256 v3 input protocol"):
        fixed.load_flexible_model(tmp_path)


@pytest.mark.parametrize(
    "key",
    ["encoding_layout", "input_protocol_source_sha256", "input_intake_source_sha256"],
)
def test_v3_loader_rejects_layout_and_source_identity_changes(tmp_path, key):
    config = valid_v3_config()
    config[key] = "changed"
    (tmp_path / "model_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="layout|implementation changed"):
        fixed.load_flexible_model(tmp_path)


def test_valid_v3_loader_delegates_only_after_protocol_and_identity_checks(
    tmp_path, monkeypatch
):
    (tmp_path / "model_config.json").write_text(json.dumps(valid_v3_config()))
    calls = []
    expected = object()

    def loader(*args):
        calls.append(args)
        return expected

    monkeypatch.setattr(fixed, "load_flexible_model_v1", loader)
    assert fixed.load_flexible_model(tmp_path, "cpu", torch.float32) is expected
    assert calls == [(tmp_path, "cpu", torch.float32)]
