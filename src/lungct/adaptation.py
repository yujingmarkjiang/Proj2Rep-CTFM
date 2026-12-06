"""Last-stage CT adaptation with fixed foundation normalization statistics."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class StableCTEncoder(nn.Module):
    'Train final-stage weights and affine parameters; keep buffers unchanged.'

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.encoder.layers[-1].requires_grad_(True)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)[-1].float().mean(dim=(2, 3, 4))


def stability_loss(features, teacher, reference_std, global_features=None):
    'Pair alignment + original-feature anchor + distributed variance guard.'
    if features.ndim != 2 or features.shape[0] < 2 or features.shape[0] % 2:
        raise ValueError("Features must contain complete adjacent reconstruction pairs")
    if teacher.shape != features.shape or reference_std.shape != features.shape[1:]:
        raise ValueError("Teacher or reference variance shape differs from features")
    if global_features is not None and (
        global_features.ndim != 2
        or global_features.shape[1:] != features.shape[1:]
        or global_features.shape[0] < features.shape[0]
    ):
        raise ValueError("Invalid global feature matrix")
    normalized = F.normalize(features, dim=-1)
    target = F.normalize(teacher, dim=-1)
    pair = (1 - (normalized[0::2] * normalized[1::2]).sum(-1)).mean()
    anchor = (normalized - target).square().sum(-1).mean()
    global_features = features if global_features is None else global_features
    variance = F.relu(
        0.5 * reference_std - torch.sqrt(global_features.var(0, unbiased=False) + 1e-8)
    ).square().mean() / reference_std.square().mean().clamp_min(1e-8)
    return pair + anchor + 0.1 * variance, (pair, anchor, variance)
