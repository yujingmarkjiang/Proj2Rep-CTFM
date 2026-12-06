"""Trainability, missing-modality, pooling and task-balanced supervision checks."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_shared_llm import balanced_batches, training_persistence_scale

from lungct.shared_llm import (
    SharedLungLLM,
    build_shared_model,
    collate_inputs,
    load_shared_model,
    multitask_loss,
    prepare_record_inputs,
    save_shared_model,
)


class TinyBackbone(nn.Module):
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


def model(dropout=0):
    return SharedLungLLM(
        TinyBackbone(),
        feature_dim=3,
        prefix_tokens=2,
        projection_hidden=4,
        head_hidden=4,
        modality_dropout=dropout,
        head_dropout=0,
    )


def test_only_adapter_and_tasks_train_and_ct_encoder_detached():
    m = model()
    features = torch.randn(2, 2, 3, requires_grad=True)
    before = m.backbone.embedding.weight.detach().clone()
    out = m(
        torch.tensor([[1, 2], [3, 4]]),
        torch.ones(2, 2, dtype=torch.long),
        features,
        torch.tensor([True, False]),
    )
    out["copd_logit"].sum().backward()
    assert features.grad is None
    assert m.backbone.embedding.weight.grad is None
    assert m.backbone.lora_scale.grad is not None
    assert torch.equal(before, m.backbone.embedding.weight)
    invalid = TinyBackbone()
    invalid.embedding.requires_grad_(True)
    with pytest.raises(ValueError):
        SharedLungLLM(invalid)


def test_padding_and_missing_modality_do_not_change_predictions():
    m = model(dropout=1)
    m.train()
    a = m(
        torch.tensor([[1, 2, 0], [1, 2, 0]]),
        torch.tensor([[1, 1, 0], [1, 1, 0]]),
        torch.randn(2, 2, 3),
        torch.tensor([True, False]),
    )
    torch.testing.assert_close(a["copd_logit"][0], a["copd_logit"][1])
    m.eval()
    left = m(
        torch.tensor([[0, 1, 2]]),
        torch.tensor([[0, 1, 1]]),
        torch.randn(1, 2, 3),
        torch.tensor([False]),
    )
    right = m(
        torch.tensor([[1, 2, 0]]),
        torch.tensor([[1, 1, 0]]),
        torch.randn(1, 2, 3),
        torch.tensor([False]),
    )
    torch.testing.assert_close(left["copd_logit"], right["copd_logit"])


def test_loss_equal_tasks_and_equal_patients_with_variable_visits():
    outputs = {
        "fibrosis_slope_1000ml": torch.zeros(3, requires_grad=True),
        "copd_logit": torch.zeros(3, requires_grad=True),
    }
    result = multitask_loss(
        outputs,
        torch.tensor([0, 0, 1]),
        torch.tensor([3000.0, 3000.0, 0]),
        torch.ones(3, 2),
        torch.tensor([[2000.0, 2000.0], [1000.0, 0.0], [0.0, 0.0]]),
        torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
        torch.tensor([0.0, 0.0, 1.0]),
    )
    assert float(result["fibrosis_mse"].detach()) == pytest.approx(2.5)
    assert float(result["copd_bce"].detach()) == pytest.approx(np.log(2))
    assert float(result["loss"].detach()) == pytest.approx((2.5 + np.log(2)) / 2)
    result["loss"].backward()
    assert outputs["fibrosis_slope_1000ml"].grad is not None


def test_balanced_sampler_every_rank_and_epoch():
    rows = [{"task": "fibrosis"}] * 5 + [{"task": "copd"}] * 19
    batches = [list(balanced_batches(rows, 2, rank, 3, 123, 1)) for rank in range(3)]
    assert len({len(b) for b in batches}) == 1
    for rank in batches:
        for batch in rank:
            assert len(batch) == 4
            assert sum(rows[i]["task"] == "fibrosis" for i in batch) == 2
    visited = {i for rank in batches for batch in rank for i in batch}
    assert visited == set(range(len(rows)))


def test_loss_normalizer_is_equal_patient_and_training_only():
    rows = [
        {
            "task": "fibrosis",
            "baseline_fvc_ml": 3000,
            "targets": [{"fvc_ml": 2900}, {"fvc_ml": 2900}],
        },
        {"task": "fibrosis", "baseline_fvc_ml": 3000, "targets": [{"fvc_ml": 2500}]},
        {"task": "copd", "label": 1},
    ]
    assert training_persistence_scale(rows) == pytest.approx(
        np.sqrt((100**2 + 500**2) / 2)
    )


def test_target_free_input_encoding_and_binary_presence():
    class Tokenizer:
        def __call__(self, prompt, **kwargs):
            return {"input_ids": [1, 2]}

    encoded = prepare_record_inputs(
        {"patient_id": "a", "task": "copd", "prompt": "Age 60"}, Tokenizer()
    )
    assert not encoded["ct_present"]
    batch = collate_inputs([encoded], 0)
    assert batch["ct_features"].shape == (1, 9, 2560)
    assert batch["ct_present"].dtype == torch.bool


@pytest.mark.parametrize("prior_mode", ["none", "fixed_baseline_residual"])
def test_actual_qwen_peft_save_reload_prediction_parity(tmp_path, prior_mode):
    from transformers import AutoModel, Qwen3Config

    base = tmp_path / "base"
    configuration = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    AutoModel.from_config(configuration).save_pretrained(base)
    original = build_shared_model(
        base,
        lora_r=2,
        lora_alpha=4,
        dtype=torch.float32,
        feature_dim=3,
        prefix_tokens=2,
        projection_hidden=4,
        head_hidden=4,
        head_dropout=0,
        clinical_prior_mode=prior_mode,
        clinical_prior_config={} if prior_mode != "none" else None,
    )
    original.eval()
    with torch.no_grad():
        original.fibrosis_head[-1].bias.fill_(-0.2)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "ct_features": torch.randn(1, 2, 3),
        "ct_present": torch.tensor([True]),
        "fibrosis_prior": torch.tensor([-0.3]),
        "copd_prior": torch.tensor([1.2]),
    }
    expected = original(**inputs)
    destination = tmp_path / "checkpoint"
    save_shared_model(original, destination, base)
    restored = load_shared_model(destination, dtype=torch.float32)
    actual = restored(**inputs)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-7, rtol=1e-6)


def test_zero_initialized_residual_heads_exactly_preserve_fixed_prior():
    m = SharedLungLLM(
        TinyBackbone(),
        feature_dim=3,
        prefix_tokens=2,
        projection_hidden=4,
        head_hidden=4,
        modality_dropout=0,
        head_dropout=0,
        clinical_prior_mode="fixed_baseline_residual",
        clinical_prior_config={},
    )
    prior_fvc, prior_copd = torch.tensor([-0.21]), torch.tensor([1.2])
    output = m(
        torch.tensor([[1, 2]]),
        torch.ones(1, 2, dtype=torch.long),
        torch.randn(1, 2, 3),
        torch.tensor([True]),
        prior_fvc,
        prior_copd,
    )
    torch.testing.assert_close(
        output["fibrosis_slope_1000ml"], prior_fvc, rtol=0, atol=0
    )
    torch.testing.assert_close(output["copd_logit"], prior_copd, rtol=0, atol=0)
