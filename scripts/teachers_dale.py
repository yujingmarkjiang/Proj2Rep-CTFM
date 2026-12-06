'Third image foundation model as teacher: DALE-CT-0, a two-dimensional ViT-Large trained self-supervised (LeJEPA) on chest CT.'

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/pretrained/dale_ct_0"
DIM, GRID, STRIDE, SIZE = 1024, 4, 2, 256


class Dale(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        from safetensors.torch import load_file

        config = json.loads((WEIGHTS / "config.json").read_text())
        self.vit = timm.create_model(config["architecture"], pretrained=False, **config["model_args"])
        self.vit.load_state_dict(load_file(WEIGHTS / "model.safetensors"), strict=True)
        self.vit.set_grad_checkpointing(True)

    def to(self, *args, memory_format=None, **kwargs):  
        return super().to(*args, **kwargs)

    def forward(self, x):
        b = x.shape[0]
        hu = x[:, 0, ::STRIDE] * 3072 - 1024  
        s = hu.shape[1]
        x = ((hu.clamp(-997.0, 888.0) + 142.39) / 360.97).reshape(b * s, 1, *hu.shape[2:])
        if x.shape[-1] != SIZE:
            x = F.interpolate(x, (SIZE, SIZE), mode="bilinear", align_corners=False)
        t = self.vit.forward_features(x).float()  
        n = (SIZE // 16) ** 2
        cls, patches = t[:, 0], t[:, -n:]
        side = SIZE // 16
        grid = F.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(b * s, DIM, side, side), GRID).flatten(2).transpose(1, 2)
        return cls.reshape(b, s, DIM).mean(1), grid.reshape(b, s, GRID * GRID, DIM).mean(1)


def teacher(device):
    return Dale().to(device).eval().requires_grad_(False)


@torch.no_grad()
def teach(model, image):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(image)


class Student(Dale):
    """Trainable copy of the teacher for the measurement encoder; accepts (and ignores) the acquisition descriptor."""

    def forward(self, x, c=None):
        return super().forward(x)
