"""Spatial detector encoder and masked native-sample reconstruction task."""

import torch
from torch import nn
from torch.nn import functional as F



HEIGHT, WIDTH = 64, 896
SCALE = 8.0


def masked_inputs(x, rows, cols, generator, mask_size):
    """Paired interpolation controls from the *visible* perimeter of each hole."""
    b, h, w = x.shape
    rh, cw = mask_size
    
    shifts = [
        torch.randint(
            1, cell - size, (b, h // 16, w // 64), device=x.device, generator=generator
        )
        .repeat_interleave(16, 1)
        .repeat_interleave(64, 2)
        for cell, size in [(16, rh), (64, cw)]
    ]
    y = torch.arange(h, device=x.device)[None, :, None]
    z = torch.arange(w, device=x.device)[None, None, :]
    lo_y = y // 16 * 16 + shifts[0] - 1
    hi_y = lo_y + rh + 1
    lo_z = z // 64 * 64 + shifts[1] - 1
    hi_z = lo_z + cw + 1
    valid = (y < rows[:, None, None]) & (z < cols[:, None, None])
    mask = (
        (y > lo_y)
        & (y < hi_y)
        & (z > lo_z)
        & (z < hi_z)
        & (hi_y < rows[:, None, None])
        & (hi_z < cols[:, None, None])
    )
    ty = ((y - lo_y) / (rh + 1)).clamp(0, 1)
    tz = ((z - lo_z) / (cw + 1)).clamp(0, 1)
    vertical = torch.lerp(x.gather(1, lo_y), x.gather(1, hi_y), ty)
    horizontal = torch.lerp(x.gather(2, lo_z), x.gather(2, hi_z), tz)
    wy = ((y - lo_y) * (hi_y - y)).clamp_min(1)
    wz = ((z - lo_z) * (hi_z - z)).clamp_min(1)
    base = (vertical * wz + horizontal * wy) / (wy + wz)
    return (
        torch.stack(
            [
                torch.where(mask, base, x),
                torch.where(mask, vertical - horizontal, 0),
                mask.float(),
                valid.float(),
            ],
            1,
        ),
        mask,
        vertical,
        horizontal,
    )


class ResBlock(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.branch(x)


class ProjectionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(4, 48, (4, 8), stride=(4, 8))
        self.low = nn.Sequential(
            ResBlock(48), nn.Conv2d(48, 96, 2, stride=2), ResBlock(96), ResBlock(96, 2)
        )
        self.deep = nn.Sequential(
            nn.Conv2d(96, 128, 2, stride=2),
            ResBlock(128),
            ResBlock(128, 2),
            ResBlock(128),
        )
        self.project = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.SiLU())
        self.angle = nn.Linear(128, 2)
        self.decode = nn.Sequential(nn.Conv2d(128 + 96, 96, 1), ResBlock(96))
        self.patches = nn.Sequential(
            nn.Conv2d(96 + 48, 48, 1), ResBlock(48), nn.Conv2d(48, 32, 1)
        )
        
        nn.init.normal_(self.patches[-1].weight, std=0.001)
        nn.init.zeros_(self.patches[-1].bias)

    def forward(self, inp):
        a = self.local(inp)
        b = self.low(a)
        c = self.deep(b)
        weight = F.adaptive_avg_pool2d(inp[:, 3:4], c.shape[-2:])
        embedding = self.project(
            (c * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1)
        )
        decoded = self.decode(
            torch.cat([F.interpolate(c, size=b.shape[-2:], mode="nearest"), b], 1)
        )
        patch = self.patches(
            torch.cat([F.interpolate(decoded, size=a.shape[-2:], mode="nearest"), a], 1)
        )
        n, _, h, w = patch.shape
        residual = (
            patch.reshape(n, 4, 8, h, w).permute(0, 3, 1, 4, 2).reshape(n, h * 4, w * 8)
        )
        return inp[:, 0] + residual.float(), embedding, self.angle(embedding).float()


def bare_input(x, rows, cols):
    y = torch.arange(x.shape[1], device=x.device)[None, :, None]
    z = torch.arange(x.shape[2], device=x.device)[None, None, :]
    valid = ((y < rows[:, None, None]) & (z < cols[:, None, None])).float()
    return torch.stack([x, torch.zeros_like(x), torch.zeros_like(x), valid], 1)
