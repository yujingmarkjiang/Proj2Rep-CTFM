"""Capacity mode trains the saved small modules without unfreezing foundation weights."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import train_lung_capacity as capacity
from test_clinical_fusion import fusion_pair


def test_capacity_unfreezes_tasks_but_keeps_pretrained_base_and_exact_weights(
    monkeypatch,
):
    _, model = fusion_pair()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.backbone.peft_config = {"default": SimpleNamespace(lora_dropout=0.05)}
    model.copd_head.add_module("capacity_test_dropout", nn.Dropout(0.3))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    monkeypatch.setattr(capacity, "load_fusion_model", lambda *args, **kwargs: model)
    fitted = capacity.capacity_model("unused_synthetic_source", disable_dropout=True)
    for name, parameter in fitted.named_parameters():
        assert parameter.requires_grad == (
            not name.startswith("backbone.") or "lora_" in name
        )
    assert not fitted.freeze_original_tasks
    assert all(
        module.p == 0 for module in fitted.modules() if isinstance(module, nn.Dropout)
    )
    assert fitted.backbone.peft_config["default"].lora_dropout == 0
    assert fitted.architecture_config["head_dropout"] == 0
    for key, value in fitted.state_dict().items():
        assert torch.equal(value, before[key])


def test_training_selection_is_training_score_and_rejects_invalid_scores():
    assert (
        capacity.training_selection_score(
            {"joint_selection_score": 0.01, "validation_score": 99}
        )
        == 0.01
    )
    with pytest.raises(ValueError):
        capacity.training_selection_score({"joint_selection_score": float("nan")})
