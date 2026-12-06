"""Target-free numeric fusion and causal warm-start checks on synthetic records."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.clinical_fusion import (
    ClinicalFusionLLM,
    clinical_numeric_raw,
    configure_fusion_training,
    fit_numeric_state,
    load_fusion_model,
    numeric_vector,
    save_fusion_model,
)
from lungct.shared_llm import SharedLungLLM, build_shared_model


def fibrosis(patient="f0", age=60, fvc=3000):
    return {
        "patient_id": patient,
        "split": "train",
        "task": "fibrosis",
        "baseline_age": age,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
        "baseline_fvc_ml": fvc,
        "baseline_percent": 80,
        "baseline_week": -2,
        "landmark_week": 0,
        "targets": [{"week": 26, "elapsed_years": 28 / 52, "fvc_ml": 2800}],
    }


def copd(patient="c0", age=60, height=170, bmi=25):
    return {
        "patient_id": patient,
        "split": "train",
        "task": "copd",
        "features": {
            "age_years": age,
            "female": 0,
            "smoking_status": "former",
            "height_cm": height,
            "bmi": bmi,
            "pre_fev1_ml": 2000,
            "pre_fvc_ml": 3000,
            "pre_fev1_fvc": 2 / 3,
            "pre_pef_ml_s": 5000,
            "pre_fef257_ml_s": 1200,
        },
        "label": 1,
        "target": {"post_fev1_ml": 2200, "post_fvc_ml": 3100},
    }


def training_rows():
    return [fibrosis(), fibrosis("f1", 70, 3500), copd(), copd("c1", 70, 180, 30)]


def test_numeric_preprocessing_rejects_nontraining_and_duplicate_patients():
    rows = training_rows()
    state = fit_numeric_state(rows)
    assert set(state["train_patient_ids"]) == {row["patient_id"] for row in rows}
    invalid = copy.deepcopy(rows)
    invalid[0]["split"] = "validation"
    with pytest.raises(ValueError):
        fit_numeric_state(invalid)
    with pytest.raises(ValueError):
        fit_numeric_state(rows + [copy.deepcopy(rows[0])])


def test_precise_numeric_vector_shape_missingness_and_task_indicators():
    rows = training_rows()
    state = fit_numeric_state(rows)
    first = numeric_vector(rows[0], state)
    second = numeric_vector(rows[2], state)
    assert first.shape == second.shape == (32,)
    assert first.dtype == second.dtype == np.float32
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert np.array_equal(first[-2:], [1, 0])
    assert np.array_equal(second[-2:], [0, 1])
    missing = copd(height=None, bmi=None)
    transformed = numeric_vector(missing, state)
    assert np.isfinite(transformed).all()
    assert transformed[15:30].sum() >= second[15:30].sum() + 2


def test_numeric_preprocessing_is_task_specific_and_target_free():
    rows = training_rows()
    original = fit_numeric_state(rows)
    changed = copy.deepcopy(rows)
    for row in changed:
        row["patient_id"] += "_renamed"
        row["prompt"] = "future clinical label: positive; FVC 999999"
        row["numeric_features"] = [999999] * 32
        if row["task"] == "fibrosis":
            row["targets"] = [{"fvc_ml": 999999, "week": 999}]
        else:
            row["label"] = 1 - row["label"]
            row["target"] = {"post_fev1_ml": 999999}
    transformed = fit_numeric_state(changed)
    for before, after in zip(rows, changed, strict=True):
        np.testing.assert_allclose(
            clinical_numeric_raw(before), clinical_numeric_raw(after), equal_nan=True
        )
        np.testing.assert_array_equal(
            numeric_vector(before, original), numeric_vector(after, transformed)
        )
    changed_copd = copy.deepcopy(rows)
    for row in changed_copd:
        if row["task"] == "copd":
            row["features"]["age_years"] += 5
            row["features"]["pre_pef_ml_s"] += 1000
    other_task_state = fit_numeric_state(changed_copd)
    np.testing.assert_array_equal(
        numeric_vector(rows[0], original), numeric_vector(rows[0], other_task_state)
    )


def test_all_missing_numeric_columns_remain_finite_and_flagged():
    rows = training_rows()
    for row in rows:
        if row["task"] == "copd":
            row["features"]["height_cm"] = None
            row["features"]["bmi"] = None
    state = fit_numeric_state(rows)
    assert np.isfinite(numeric_vector(rows[2], state)).all()
    assert numeric_vector(rows[2], state)[15:30].sum() >= 2


class TinyCausalBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(20, 8)
        self.embedding.requires_grad_(False)
        self.lora_scale = nn.Parameter(torch.tensor(1.0))

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask, **kwargs):
        hidden = (inputs_embeds * attention_mask[:, :, None]).cumsum(
            1
        ) * self.lora_scale
        return SimpleNamespace(last_hidden_state=hidden)


def fusion_pair():
    architecture = {
        "feature_dim": 3,
        "prefix_tokens": 2,
        "projection_hidden": 4,
        "head_hidden": 4,
        "modality_dropout": 0,
        "head_dropout": 0,
    }
    base = SharedLungLLM(TinyCausalBackbone(), **architecture)
    with torch.no_grad():
        base.fibrosis_head[-1].weight.normal_(std=0.05)
        base.fibrosis_head[-1].bias.fill_(-0.2)
    fusion = ClinicalFusionLLM(
        copy.deepcopy(base.backbone),
        fit_numeric_state(training_rows()),
        query_hidden=4,
        fusion_head_hidden=4,
        **architecture,
    )
    result = fusion.load_state_dict(base.state_dict(), strict=False)
    assert not result.unexpected_keys
    return base, fusion


def inputs():
    return {
        "input_ids": torch.tensor([[1, 2, 0], [3, 4, 5]]),
        "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
        "ct_features": torch.randn(2, 2, 3, requires_grad=True),
        "ct_present": torch.tensor([True, False]),
    }


def test_new_numeric_queries_preserve_nonzero_warmstart_heads_exactly():
    torch.manual_seed(42)
    base, fusion = fusion_pair()
    base.eval()
    fusion.eval()
    batch = inputs()
    original = base(**batch)
    actual = fusion(**batch, numeric_features=torch.randn(2, 32))
    for key in ["fibrosis_slope_1000ml", "copd_logit"]:
        torch.testing.assert_close(actual[key], original[key], atol=1e-7, rtol=1e-6)


def test_numeric_query_and_skip_learn_after_first_head_update_without_encoder_gradients():
    torch.manual_seed(43)
    _, model = fusion_pair()
    model.train()
    batch = inputs()
    numeric = torch.linspace(-1, 1, 64).reshape(2, 32)
    frozen = model.backbone.embedding.weight.detach().clone()
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.01
    )
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        result = model(**batch, numeric_features=numeric)
        loss = (
            (result["fibrosis_slope_1000ml"] - torch.tensor([-0.4, 0.1]))
            .square()
            .mean()
        )
        loss += nn.functional.binary_cross_entropy_with_logits(
            result["copd_logit"], torch.tensor([0.0, 1.0])
        )
        loss.backward()
        if _ == 0:
            optimizer.step()
    for module in [
        model.numeric_projector,
        model.query_fibrosis_head,
        model.query_copd_head,
        model.numeric_fibrosis_skip,
        model.numeric_copd_skip,
    ]:
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )
    assert model.backbone.embedding.weight.grad is None
    assert torch.equal(model.backbone.embedding.weight, frozen)
    assert batch["ct_features"].grad is None


def test_appended_query_padding_does_not_change_semantics_after_learning():
    torch.manual_seed(44)
    _, model = fusion_pair()
    model.eval()
    with torch.no_grad():
        model.query_fibrosis_head[-1].bias.fill_(0.03)
    numeric = torch.randn(1, 32)
    shared = {
        "ct_features": torch.randn(1, 2, 3),
        "ct_present": torch.tensor([False]),
        "numeric_features": numeric,
    }
    left = model(
        input_ids=torch.tensor([[0, 1, 2]]),
        attention_mask=torch.tensor([[0, 1, 1]]),
        **shared,
    )
    right = model(
        input_ids=torch.tensor([[1, 2, 0]]),
        attention_mask=torch.tensor([[1, 1, 0]]),
        **shared,
    )
    for key in ["fibrosis_slope_1000ml", "copd_logit"]:
        torch.testing.assert_close(left[key], right[key], atol=1e-7, rtol=1e-6)


def test_frozen_original_heads_do_not_inject_training_dropout():
    _, model = fusion_pair()
    configure_fusion_training(model, freeze_adapter=True, freeze_original_tasks=True)
    model.train()
    assert not model.fibrosis_head.training
    assert not model.copd_head.training
    assert all(not p.requires_grad for p in model.fibrosis_head.parameters())
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert model.query_fibrosis_head.training
    assert any(p.requires_grad for p in model.query_fibrosis_head.parameters())


@pytest.mark.parametrize(
    "invalid", [torch.tensor([0.0]), torch.tensor([float("nan"), 0.0])]
)
def test_fixed_prior_shape_and_finiteness_checked(invalid):
    model = ClinicalFusionLLM(
        TinyCausalBackbone(),
        fit_numeric_state(training_rows()),
        feature_dim=3,
        prefix_tokens=2,
        projection_hidden=4,
        head_hidden=4,
        query_hidden=4,
        fusion_head_hidden=4,
        clinical_prior_mode="fixed_baseline_residual",
        clinical_prior_config={},
    )
    with pytest.raises(ValueError):
        model(
            **inputs(),
            numeric_features=torch.randn(2, 32),
            fibrosis_prior=invalid,
            copd_prior=torch.zeros(2),
        )


def test_actual_qwen_fusion_save_reload_parity(tmp_path):
    from transformers import AutoModel, Qwen3Config

    base_path = tmp_path / "base"
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    AutoModel.from_config(config).save_pretrained(base_path)
    architecture = {
        "feature_dim": 3,
        "prefix_tokens": 2,
        "projection_hidden": 4,
        "head_hidden": 4,
        "head_dropout": 0,
        "modality_dropout": 0,
    }
    original = build_shared_model(
        base_path, lora_r=2, lora_alpha=4, dtype=torch.float32, **architecture
    )
    original.eval()
    model = ClinicalFusionLLM(
        original.backbone,
        fit_numeric_state(training_rows()),
        query_hidden=4,
        fusion_head_hidden=4,
        **architecture,
    )
    model.load_state_dict(original.state_dict(), strict=False)
    model.eval()
    batch = inputs()
    baseline = original(**batch)
    batch["numeric_features"] = torch.randn(2, 32)
    initial = model(**batch)
    for key in ["fibrosis_slope_1000ml", "copd_logit"]:
        torch.testing.assert_close(initial[key], baseline[key], atol=1e-7, rtol=1e-6)
    with torch.no_grad():
        model.numeric_copd_skip[-1].bias.fill_(0.03)
    expected = model(**batch)
    destination = tmp_path / "fusion"
    save_fusion_model(model, destination, base_path, {"r": 2, "alpha": 4})
    restored = load_fusion_model(destination, dtype=torch.float32)
    actual = restored(**batch)
    for key in ["fibrosis_slope_1000ml", "copd_logit"]:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-7, rtol=1e-6)
    numeric_path = destination / "clinical_numeric_state.json"
    numeric_path.write_text(numeric_path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        load_fusion_model(destination, dtype=torch.float32)
