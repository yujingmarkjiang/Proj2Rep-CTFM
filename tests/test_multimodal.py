"""Native tiny-Qwen checks for a frozen-language-model image prefix."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import multimodal_smoke

from lungct.multimodal import ImagePrefixCausalLM


def tiny_model(**kwargs):
    torch.manual_seed(9)
    config = Qwen3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    language = Qwen3ForCausalLM(config)
    return ImagePrefixCausalLM(
        language, feature_dim=8, prefix_tokens=2, projection_hidden=12, **kwargs
    )


def example():
    features = torch.randn(2, 8)
    tokens = torch.tensor([[0, 0, 4, 5, 6], [7, 8, 9, 0, 0]])
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 0, 0]])
    labels = torch.tensor([[0, 0, -100, 5, 6], [-100, 8, 9, 0, 0]])
    return features, tokens, mask, labels


def test_prefix_preserves_padding_prompt_labels_and_visible_positions():
    model = tiny_model()
    features, tokens, mask, labels = example()
    original = labels.clone()
    prepared = model.prepare_inputs(features, tokens, mask, labels)
    assert prepared["inputs_embeds"].shape == (2, 7, 32)
    assert prepared["attention_mask"].tolist() == [
        [1, 1, 0, 0, 1, 1, 1],
        [1, 1, 1, 1, 1, 0, 0],
    ]
    assert prepared["labels"].tolist() == [
        [-100, -100, -100, -100, -100, 5, 6],
        [-100, -100, -100, 8, 9, -100, -100],
    ]
    assert prepared["position_ids"].tolist() == [
        [0, 1, 0, 0, 2, 3, 4],
        [0, 1, 2, 3, 4, 0, 0],
    ]
    assert torch.equal(labels, original)


def test_gradient_crosses_frozen_lm_and_only_projector_parameters_update():
    model = tiny_model()
    features, tokens, mask, labels = example()
    features.requires_grad_()
    language_before = {
        n: p.detach().clone() for n, p in model.language_model.named_parameters()
    }
    projection_before = {
        n: p.detach().clone() for n, p in model.projector.named_parameters()
    }
    model.train()
    assert not model.language_model.training
    optimizer = torch.optim.AdamW(model.projector.parameters(), lr=1e-2)
    result = model(features, tokens, mask, labels, use_cache=False)
    assert result.logits.shape == (2, 7, 48)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    gradients = [p.grad for p in model.projector.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) for g in gradients)
    assert features.grad is None
    assert all(
        p.grad is None and not p.requires_grad
        for p in model.language_model.parameters()
    )
    optimizer.step()
    assert any(
        not torch.equal(p, projection_before[n])
        for n, p in model.projector.named_parameters()
    )
    assert all(
        torch.equal(p, language_before[n])
        for n, p in model.language_model.named_parameters()
    )


def test_native_generate_returns_new_tokens_and_supports_left_padding():
    model = tiny_model().eval()
    tokens = torch.tensor([[0, 4, 5], [6, 7, 8]])
    output = model.generate(
        torch.randn(2, 8),
        tokens,
        tokens.ne(0),
        max_new_tokens=3,
        min_new_tokens=3,
        do_sample=False,
        use_cache=True,
    )
    assert output.shape == (2, 3)
    assert output.dtype == torch.long


def test_generation_rejects_right_padding():
    model = tiny_model()
    features, tokens, mask, _labels = example()
    with pytest.raises(ValueError, match="left-padded"):
        model.generate(features, tokens, mask, max_new_tokens=1)


@pytest.mark.parametrize(
    "bad", [torch.randn(2, 7), torch.randn(2, 1, 8), torch.full((2, 8), float("nan"))]
)
def test_bad_features_rejected(bad):
    model = tiny_model()
    with pytest.raises(ValueError, match="features|CT features"):
        model(bad, torch.tensor([[4, 5], [6, 7]]))


def test_opt_in_preserves_caller_parameter_policy_and_encoder_gradient():
    model = tiny_model(freeze_language_model=False, detach_features=False)
    for parameter in model.language_model.parameters():
        parameter.requires_grad_(False)
    
    parameter = model.language_model.lm_head.weight
    parameter.requires_grad_(True)
    model.train()
    assert model.language_model.training
    features, tokens, mask, labels = example()
    features.requires_grad_()
    model(features, tokens, mask, labels, use_cache=False).loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert parameter.grad is not None


def test_input_shapes_masks_and_label_ownership_rejected():
    model = tiny_model()
    features, tokens, mask, labels = example()
    with pytest.raises(ValueError, match="Attention mask"):
        model(features, tokens, torch.full_like(mask, 2))
    with pytest.raises(ValueError, match="Labels"):
        model(features, tokens, mask, labels[:, :-1])
    with pytest.raises(ValueError, match="owns"):
        model(features, tokens, mask, labels, inputs_embeds=torch.randn(2, 5, 32))


def test_smoke_frozen_digest_covers_nonpersistent_buffers():
    model = torch.nn.Linear(2, 3)
    model.register_buffer("runtime_state", torch.tensor([1.0]), persistent=False)
    assert "runtime_state" not in model.state_dict()
    original = multimodal_smoke.state_digest(model)
    assert original["named_tensor_entries"] == {"parameter": 2, "buffer": 1}
    model.runtime_state.add_(1)
    assert multimodal_smoke.state_digest(model) != original


def test_smoke_prompt_excludes_report_and_source_answer():
    class Tokenizer:
        eos_token_id = 999

        def apply_chat_template(self, messages, **_kwargs):
            return "\n".join(message["content"] for message in messages)

        def __call__(self, text, **_kwargs):
            return {"input_ids": [ord(character) for character in text]}

    encoded = multimodal_smoke.encode_record(
        {
            "question": "Is a nodule visible?",
            "answer": "No.",
            "context": "PRIVATE_REPORT_MARKER",
        },
        Tokenizer(),
    )
    assert "PRIVATE_REPORT_MARKER" not in encoded["prompt"]
    assert "No." not in encoded["prompt"]
    boundary = len(encoded["prompt_ids"])
    assert encoded["labels"][:boundary] == [-100] * boundary
    assert encoded["labels"][boundary:] == [ord("N"), ord("o"), ord("."), 999]


def test_smoke_collation_uses_answer_mask_and_generation_left_padding():
    examples = [
        {"prompt_ids": [3, 4], "input_ids": [3, 4, 5], "labels": [-100, -100, 5]},
        {"prompt_ids": [6], "input_ids": [6, 7], "labels": [-100, 7]},
    ]
    batch = multimodal_smoke.collate(examples, 0)
    assert batch["labels"].tolist() == [[-100, -100, 5], [-100, 7, -100]]
    prompts = multimodal_smoke.collate(examples, 0, prompts_only=True)
    assert prompts["input_ids"].tolist() == [[3, 4], [0, 6]]
    assert prompts["attention_mask"].tolist() == [[1, 1], [0, 1]]
    assert "labels" not in prompts
