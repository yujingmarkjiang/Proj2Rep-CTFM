"""Patch transformer for absolute-flow, cumulative-volume and flow-volume traces."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        att = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(att.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class SpirometryEncoder(nn.Module):
    def __init__(self, width=192, depth=6, heads=6):
        super().__init__()
        self.input = nn.Linear(12, width)
        self.position = nn.Parameter(torch.zeros(1, 33, width))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.Sequential(
            *(Block(width, heads) for _ in range(depth)), nn.LayerNorm(width)
        )
        self.decode = nn.Linear(width, 12)
        self.project = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 96)
        )
        nn.init.normal_(self.position, std=0.02)

    def tokens(self, x, mask=None):
        if x.ndim != 3 or x.shape[1:] != (3, 128):
            raise ValueError("Expected three 128-point spirometry traces")
        patches = x.reshape(-1, 3, 32, 4).transpose(1, 2).reshape(-1, 32, 12)
        tokens = self.input(patches)
        if mask is not None:
            tokens = torch.where(mask[..., None], self.mask_token, tokens)
        tokens = (
            torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1) + self.position
        )
        return self.blocks(tokens), patches

    def embed(self, x):
        return self.tokens(x)[0][:, 0].float()

    def forward(self, x, mask):
        tokens, target = self.tokens(x, mask)
        recon = self.decode(tokens[:, 1:]).float()
        masked_mse = (
            ((recon - target) ** 2).mean(-1) * mask
        ).sum() / mask.sum().clamp_min(1)
        z = F.normalize(self.project(tokens[:, 0]).float(), dim=-1)
        a, b = z.chunk(2)
        logits = a @ b.T / 0.09
        ids = torch.arange(len(a), device=x.device)
        contrast = (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) / 2
        retrieval = (logits.argmax(1) == ids).float().mean()
        return masked_mse, contrast, retrieval
