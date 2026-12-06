"""Anchoring, temporal basis, preserved source behavior and curve trainability."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lungct.clinical_fusion import (
    ClinicalFusionLLM,
    fit_numeric_state,
    save_fusion_model,
)
from lungct.flexible_trajectory import (
    FlexibleTrajectoryModel,
    encode_curve_records,
    forecast_fvc,
    load_flexible_model,
    save_flexible_model,
    trajectory_basis,
)
from lungct.shared_llm import build_shared_model


def records():
    return [
        {
            "patient_id": "f1",
            "task": "fibrosis",
            "split": "train",
            "baseline_age": 65,
            "baseline_sex": "Male",
            "baseline_smoking_status": "Ex-smoker",
            "baseline_fvc_ml": 3000,
            "baseline_percent": 80,
            "baseline_week": -2,
            "landmark_week": 0,
            "features_path": None,
            "targets": [{"week": 24, "elapsed_years": 0.5, "fvc_ml": 2800}],
        },
        {
            "patient_id": "c1",
            "task": "copd",
            "split": "train",
            "features_path": None,
            "label": 1,
            "features": {
                "age_years": 65,
                "female": 0,
                "smoking_status": "former",
                "height_cm": 170,
                "bmi": 25,
                "pre_fev1_ml": 2000,
                "pre_fvc_ml": 3000,
                "pre_fev1_fvc": 2 / 3,
                "pre_pef_ml_s": 5000,
                "pre_fef257_ml_s": 1000,
            },
            "target": {"post_fev1_ml": 2100, "post_fvc_ml": 3200},
        },
    ]


class TinyCausalBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
        self.embedding.requires_grad_(False)
        self.lora_scale = nn.Parameter(torch.tensor(1.0))

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask, **kwargs):
        hidden = (inputs_embeds * attention_mask[:, :, None]).cumsum(
            1
        ) * self.lora_scale
        return SimpleNamespace(last_hidden_state=hidden)


def parent_model():
    torch.manual_seed(7)
    parent = ClinicalFusionLLM(
        TinyCausalBackbone(),
        fit_numeric_state(records()),
        feature_dim=2560,
        prefix_tokens=9,
        projection_hidden=4,
        head_hidden=4,
        query_hidden=4,
        fusion_head_hidden=4,
        modality_dropout=0,
        head_dropout=0,
    )
    
    nn.init.constant_(parent.fibrosis_head[-1].weight, 0.02)
    nn.init.constant_(parent.fibrosis_head[-1].bias, -0.2)
    nn.init.constant_(parent.copd_head[-1].weight, 0.01)
    nn.init.constant_(parent.copd_head[-1].bias, 0.3)
    return parent.eval()


def test_nodal_basis_has_exact_anchor_nodes_midpoints_and_constant_tail():
    times = torch.tensor([0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.5])
    expected = torch.tensor(
        [
            [0, 0, 0, 0],
            [0.5, 0, 0, 0],
            [1, 0, 0, 0],
            [0.5, 0.5, 0, 0],
            [0, 1, 0, 0],
            [0, 0.5, 0.5, 0],
            [0, 0, 1, 0],
            [0, 0, 0.5, 0.5],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )
    actual = trajectory_basis(times)
    torch.testing.assert_close(actual, expected)
    assert (actual >= 0).all()
    assert (actual.sum(-1) <= 1).all()
    assert actual.shape == (10, 4)


@pytest.mark.parametrize("bad", [[-0.01], [float("nan")], [float("inf")]])
def test_elapsed_time_rejects_negative_or_nonfinite(bad):
    with pytest.raises(ValueError):
        trajectory_basis(torch.tensor(bad))


@pytest.mark.parametrize(
    "knots", [(), (0.0, 0.5), (0.5, 0.25), (0.5, 0.5), (0.25, float("nan"))]
)
def test_knots_must_be_finite_strictly_positive_and_increasing(knots):
    with pytest.raises(ValueError):
        trajectory_basis(torch.tensor([0.1]), knots=knots)


def test_forecast_uses_actual_baseline_clock_and_preserves_linear_parent_at_zero():
    baseline = torch.tensor([3000.0, 2500.0])
    slope = torch.tensor([-0.2, 0.1])
    elapsed = torch.tensor([[0.0, 0.5, 1.0], [0.0, 0.25, 0.75]])
    correction = torch.zeros(2, 4)
    prediction = forecast_fvc(baseline, slope, correction, elapsed)
    torch.testing.assert_close(
        prediction, baseline[:, None] + 1000 * slope[:, None] * elapsed
    )
    torch.testing.assert_close(prediction[:, 0], baseline)


def test_forecast_curve_is_piecewise_and_does_not_clip_invalid_physiology():
    baseline = torch.tensor([3000.0])
    slope = torch.tensor([-0.2])
    coefficient = torch.tensor([[1.0, -1.0, 2.0, -2.0]], requires_grad=True)
    elapsed = torch.tensor([[0.0, 0.25, 0.375, 0.5, 0.75, 1.0, 2.0]])
    prediction = forecast_fvc(baseline, slope, coefficient, elapsed)
    torch.testing.assert_close(
        prediction,
        torch.tensor([[3000.0, 3950.0, 2925.0, 1900.0, 4850.0, 800.0, 600.0]]),
    )
    prediction.square().mean().backward()
    assert coefficient.grad is not None
    assert torch.isfinite(coefficient.grad).all()
    negative = forecast_fvc(
        torch.tensor([1000.0]), slope, torch.full((1, 4), -2.0), torch.ones(1, 1)
    )
    assert (
        negative.item() < 0
    )  


def test_curve_head_starts_zero_freezes_parent_and_limits_new_levels():
    model = FlexibleTrajectoryModel(
        parent_model(), curve_hidden=8, max_correction_liters=2.0
    )
    feature_dim = model.parent.hidden_size + 32
    features = torch.randn(3, feature_dim)
    initial = model.coefficients_from_features(features)
    torch.testing.assert_close(initial, torch.zeros(3, 4), rtol=0, atol=0)
    assert not any(p.requires_grad for p in model.parent.parameters())
    assert any(p.requires_grad for p in model.curve_head.parameters())
    model.train()
    assert not model.parent.training
    with torch.no_grad():
        model.curve_head[-1].weight.fill_(1e6)
        model.curve_head[-1].bias.fill_(1e6)
    assert model.coefficients_from_features(features).abs().max() <= 2.0


def test_new_curve_gradients_do_not_update_frozen_foundation_or_parent_heads():
    model = FlexibleTrajectoryModel(parent_model(), curve_hidden=8)
    features = torch.randn(3, model.parent.hidden_size + 32)
    original = {name: p.detach().clone() for name, p in model.parent.named_parameters()}
    optimizer = torch.optim.SGD(model.curve_head.parameters(), lr=0.1)
    target = torch.tensor([[0.1, -0.1, 0.2, -0.2]]).repeat(3, 1)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = (model.coefficients_from_features(features) - target).square().mean()
        loss.backward()
        optimizer.step()
    assert model.curve_head[0].weight.grad is not None
    assert model.curve_head[0].weight.grad.abs().sum() > 0
    for name, p in model.parent.named_parameters():
        assert p.grad is None
        torch.testing.assert_close(p, original[name], rtol=0, atol=0)


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, max_length=256, **kwargs):
        ids = [sum(map(ord, word)) % 31 + 1 for word in text.split()]
        return {"input_ids": ids[:max_length]}


def expanded_records():
    original = records()
    comet = copy.deepcopy(original[0])
    comet.update(
        patient_id="COMET_f1",
        source="GEO_GSE132607",
        cohort="COMET_IPF_US",
        baseline_ever_smoker=1,
        baseline_smoking_status="Unknown ever-smoker",
        baseline_week=0,
        landmark_week=0,
    )
    tcga = copy.deepcopy(original[1])
    tcga.update(patient_id="TCGA_c1", source="TCGA_PFT", cohort="luad_tcga")
    tcga["features"].update(
        pre_fev1_ml=None,
        pre_fvc_ml=None,
        height_cm=None,
        bmi=None,
        pre_fev1_percent_predicted=65.0,
        pack_years=30.0,
    )
    return original + [comet, tcga]


def test_cache_is_target_free_for_original_comet_and_tcga_sources():
    model = FlexibleTrajectoryModel(parent_model(), curve_hidden=8)
    original = expanded_records()
    before = encode_curve_records(
        model, TinyTokenizer(), original, batch_size=4, device="cpu"
    )
    poisoned = copy.deepcopy(original)
    for row in poisoned:
        row["patient_id"] += "_renamed"
        row.update(
            prompt="Future clinical label1 and FVC999999",
            label=0,
            target={"post_fev1_fvc": 999999},
            numeric_features=[999999] * 32,
            targets=[{"week": 999, "fvc_ml": 999999}],
            fibrosis_prior=999999,
            copd_prior=999999,
        )
    after = encode_curve_records(
        model, TinyTokenizer(), poisoned, batch_size=4, device="cpu"
    )
    for first, second in zip(before, after, strict=True):
        np.testing.assert_array_equal(first["features"], second["features"])
        assert first["base_slope"] == second["base_slope"]
        assert first["copd_logit"] == second["copd_logit"]
        assert not {"label", "target", "targets"} & first.keys()


def test_cache_padding_and_curve_updates_preserve_parent_and_copd_outputs():
    model = FlexibleTrajectoryModel(parent_model(), curve_hidden=8)
    data = expanded_records()
    one = encode_curve_records(model, TinyTokenizer(), data, batch_size=1, device="cpu")
    batched = encode_curve_records(
        model, TinyTokenizer(), data, batch_size=4, device="cpu"
    )
    for first, second in zip(one, batched, strict=True):
        np.testing.assert_allclose(first["features"], second["features"], atol=1e-6)
        assert first["copd_logit"] == pytest.approx(second["copd_logit"], abs=1e-7)
        assert first["base_slope"] == pytest.approx(second["base_slope"], abs=1e-7)
    features = torch.from_numpy(np.stack([x["features"] for x in batched]))
    source_logits = [x["copd_logit"] for x in batched]
    optimizer = torch.optim.SGD(model.curve_head.parameters(), lr=0.01)
    model.train()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        (model(features) - 0.1).square().mean().backward()
        optimizer.step()
    changed = encode_curve_records(
        model, TinyTokenizer(), data, batch_size=4, device="cpu"
    )
    assert source_logits == [x["copd_logit"] for x in changed]
    assert not model.parent.training
    assert model(features).abs().sum() > 0


def test_actual_tiny_qwen_flexible_save_reload_and_parent_identity(tmp_path):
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
        "feature_dim": 2560,
        "prefix_tokens": 9,
        "projection_hidden": 4,
        "head_hidden": 4,
        "head_dropout": 0,
        "modality_dropout": 0,
    }
    source = build_shared_model(
        base_path, lora_r=2, lora_alpha=4, dtype=torch.float32, **architecture
    )
    parent = ClinicalFusionLLM(
        source.backbone,
        fit_numeric_state(records()),
        query_hidden=4,
        fusion_head_hidden=4,
        **architecture,
    )
    parent.load_state_dict(source.state_dict(), strict=False)
    parent.eval()
    parent_checkpoint = tmp_path / "parent"
    save_fusion_model(parent, parent_checkpoint, base_path, {"r": 2, "alpha": 4})
    model = FlexibleTrajectoryModel(parent, curve_hidden=8)
    with torch.no_grad():
        model.curve_head[-1].bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    checkpoint = tmp_path / "flexible"
    save_flexible_model(model, checkpoint, parent_checkpoint)
    restored = load_flexible_model(checkpoint, device="cpu", dtype=torch.float32)
    features = torch.randn(2, 64)
    torch.testing.assert_close(restored(features), model(features), rtol=0, atol=0)
    expected_cache = encode_curve_records(
        model, TinyTokenizer(), records(), device="cpu"
    )
    actual_cache = encode_curve_records(
        restored, TinyTokenizer(), records(), device="cpu"
    )
    for expected, actual in zip(expected_cache, actual_cache, strict=True):
        np.testing.assert_allclose(actual["features"], expected["features"], atol=1e-7)
        assert actual["copd_logit"] == pytest.approx(expected["copd_logit"], abs=1e-7)
    numeric_state = parent_checkpoint / "clinical_numeric_state.json"
    numeric_state.write_text(numeric_state.read_text() + "\n")
    with pytest.raises(ValueError, match="parent checkpoint changed"):
        load_flexible_model(checkpoint, device="cpu", dtype=torch.float32)
