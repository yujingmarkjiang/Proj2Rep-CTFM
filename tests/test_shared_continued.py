"""Warm-start weights and parameter activation must match actual continuation."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from train_shared_lung_continued import checkpoint_files, warm_start_model

from lungct.shared_llm import build_shared_model, save_shared_model


def test_saved_fitted_weights_continue_without_reinitialization(tmp_path):
    from transformers import AutoModel, Qwen3Config

    base = tmp_path / "base"
    AutoModel.from_config(
        Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    ).save_pretrained(base)
    source = build_shared_model(
        base,
        lora_r=2,
        lora_alpha=4,
        dtype=torch.bfloat16,
        feature_dim=3,
        prefix_tokens=2,
        projection_hidden=4,
        head_hidden=4,
        head_dropout=0,
    )
    with torch.no_grad():
        source.fibrosis_head[-1].bias.fill_(-0.21)
        source.copd_head[-1].bias.fill_(0.37)
        for name, parameter in source.backbone.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.025)
    checkpoint = tmp_path / "fitted"
    save_shared_model(source, checkpoint, base)
    before_hashes = checkpoint_files(checkpoint)
    continued = warm_start_model(checkpoint)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(continued.state_dict()[name], value, rtol=0, atol=0)
    for name, parameter in continued.backbone.named_parameters():
        assert parameter.requires_grad == ("lora_" in name)
    assert all(p.requires_grad for p in continued.fibrosis_head.parameters())
    assert checkpoint_files(checkpoint) == before_hashes
    frozen = warm_start_model(checkpoint, freeze_adapter=True)
    assert not any(p.requires_grad for p in frozen.backbone.parameters())
    assert all(p.requires_grad for p in frozen.copd_head.parameters())


def test_checkpoint_requires_actual_saved_task_modules(tmp_path):
    with pytest.raises(ValueError, match="complete saved source checkpoint"):
        checkpoint_files(tmp_path)
