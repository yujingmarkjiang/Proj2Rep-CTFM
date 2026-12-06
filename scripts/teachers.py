"Second image foundation model as teacher: MONAI's self-supervised Swin transformer (SwinUNETR encoder, CT pretraining)."

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/pretrained/swin_unetr_ssl/model_swinvit.pt"
DIM, GRID, SHAPE = 768, 4, (32, 128, 128)


class Swin(nn.Module):
    def __init__(self):
        super().__init__()
        from monai.networks.nets import SwinUNETR

        net = SwinUNETR(in_channels=1, out_channels=1, feature_size=48, spatial_dims=3, use_checkpoint=True)
        net.load_from(weights=torch.load(WEIGHTS, map_location="cpu", weights_only=False))
        self.vit = net.swinViT

    def forward(self, x):
        hu = x * 3072 - 1024
        x = ((hu + 1000) / 2000).clamp(0, 1)
        x = F.interpolate(x, SHAPE, mode="trilinear", align_corners=False)
        h = self.vit(x, normalize=True)[-1].float()
        return h.mean((2, 3, 4)), F.adaptive_avg_pool3d(h, (1, GRID, GRID)).flatten(2).transpose(1, 2)


def teacher(device):
    return Swin().to(device).eval().requires_grad_(False)


@torch.no_grad()
def teach(model, image):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(image)


class Student(Swin):
    """Trainable copy of the teacher for the measurement encoder; accepts (and ignores) the acquisition descriptor."""

    def forward(self, x, c=None):
        return super().forward(x)
