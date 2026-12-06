'Small image-prefix adaptation over a frozen native causal language model.'

from __future__ import annotations

import torch
from torch import nn


class ImagePrefixCausalLM(nn.Module):
    'Project CT features to prefix tokens while keeping pretrained weights fixed.'

    def __init__(
        self,
        language_model: nn.Module,
        feature_dim: int = 512,
        prefix_tokens: int = 4,
        projection_hidden: int = 256,
        freeze_language_model: bool = True,
        detach_features: bool = True,
    ):
        super().__init__()
        if min(feature_dim, prefix_tokens, projection_hidden) < 1:
            raise ValueError(
                "Feature, prefix and projection dimensions must be positive"
            )
        self.language_model = language_model
        self.feature_dim = feature_dim
        self.prefix_tokens = prefix_tokens
        self.detach_features = detach_features
        self.freeze_language_model = freeze_language_model
        embedding = language_model.get_input_embeddings()
        self.embedding_dim = int(embedding.weight.shape[1])
        self.projector = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, projection_hidden),
            nn.GELU(),
            nn.Linear(projection_hidden, prefix_tokens * self.embedding_dim),
        )
        nn.init.normal_(self.projector[-1].weight, std=0.01)
        nn.init.zeros_(self.projector[-1].bias)
        if freeze_language_model:
            language_model.requires_grad_(False)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_language_model:
            self.language_model.eval()
        return self

    def prepare_inputs(
        self,
        features: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        'Return explicit masks and embeddings for inspection or native LM use.'
        if features.ndim != 2 or features.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected features shaped [batch, {self.feature_dim}]")
        if input_ids.ndim != 2 or input_ids.shape[0] != features.shape[0]:
            raise ValueError("Token and image-feature batch dimensions differ")
        if input_ids.shape[1] == 0 or input_ids.dtype != torch.long:
            raise ValueError("Input IDs must be nonempty int64 token sequences")
        if (
            not features.is_floating_point()
            or not torch.isfinite(features).all().item()
        ):
            raise ValueError("CT features must be finite floating-point values")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("Attention mask and token shapes differ")
        if not torch.all((attention_mask == 0) | (attention_mask == 1)).item():
            raise ValueError("Attention mask must contain only zero or one")
        if not attention_mask.bool().any(dim=1).all().item():
            raise ValueError("Each example needs at least one visible text token")
        if labels is not None and (
            labels.shape != input_ids.shape or labels.dtype != torch.long
        ):
            raise ValueError("Labels must be int64 with the same shape as input IDs")

        projector_parameter = next(self.projector.parameters())
        image_features = features.detach() if self.detach_features else features
        image_features = image_features.to(projector_parameter)
        projected = self.projector(image_features).reshape(
            features.shape[0], self.prefix_tokens, self.embedding_dim
        )
        embedding = self.language_model.get_input_embeddings()
        token_device = embedding.weight.device
        input_ids = input_ids.to(token_device)
        text = embedding(input_ids)
        projected = projected.to(device=text.device, dtype=text.dtype)
        inputs_embeds = torch.cat((projected, text), dim=1)
        attention_mask = attention_mask.to(device=text.device, dtype=torch.long)
        prefix_mask = torch.ones(
            (features.shape[0], self.prefix_tokens),
            device=text.device,
            dtype=torch.long,
        )
        mask = torch.cat((prefix_mask, attention_mask), dim=1)
        positions = mask.cumsum(-1) - 1
        positions.masked_fill_(mask == 0, 0)
        result = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": mask,
            "position_ids": positions,
        }
        if labels is not None:
            text_labels = labels.to(text.device).clone()
            text_labels.masked_fill_(attention_mask == 0, -100)
            prefix_labels = torch.full(
                (features.shape[0], self.prefix_tokens),
                -100,
                device=text.device,
                dtype=torch.long,
            )
            result["labels"] = torch.cat((prefix_labels, text_labels), dim=1)
        return result

    def forward(self, features, input_ids, attention_mask=None, labels=None, **kwargs):
        forbidden = {"inputs_embeds", "position_ids", "past_key_values"} & kwargs.keys()
        if forbidden:
            raise ValueError(f"Prefix input preparation owns: {sorted(forbidden)}")
        prepared = self.prepare_inputs(features, input_ids, attention_mask, labels)
        
        return self.language_model(**prepared, **kwargs)

    @torch.no_grad()
    def generate(self, features, input_ids, attention_mask=None, **generation_kwargs):
        'Return newly generated token IDs (the prompt/prefix is not returned).'
        forbidden = {
            "inputs_embeds",
            "position_ids",
            "labels",
            "past_key_values",
        } & generation_kwargs.keys()
        if forbidden:
            raise ValueError(f"Prefix input preparation owns: {sorted(forbidden)}")
        prepared = self.prepare_inputs(features, input_ids, attention_mask)
        if not prepared["attention_mask"][:, -1].bool().all().item():
            raise ValueError("Generation requires left-padded or unpadded prompts")
        return self.language_model.generate(
            inputs_embeds=prepared["inputs_embeds"],
            attention_mask=prepared["attention_mask"],
            **generation_kwargs,
        )
