"""Publisher-compatible vision-only loader; no full multimodal model allocated."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from pathlib import Path

import torch


def module_from_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_vision(directory, device="cuda:0"):
    if importlib.metadata.version("transformers") != "5.6.2":
        raise RuntimeError(
            "Use the publisher-compatible NV environment with Transformers5.6.2"
        )
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

    directory = Path(directory).resolve()
    source = json.loads((directory / "config.json").read_text())
    implementation = module_from_path(
        directory / "model.py", "compact_published_nv_model"
    )
    processor_module = module_from_path(
        directory / "processor.py", "compact_published_nv_processor"
    )
    config = Qwen3_5VisionConfig(**source["vision_config"])

    class StandaloneVision3D(implementation.Vision3D):
        def __init__(self, config, **kwargs):
            super().__init__(config, **kwargs)
            
            
            self.post_init()

    vision, loading = StandaloneVision3D.from_pretrained(
        directory,
        config=config,
        input_shape=source["vit3d_input_shape"],
        patch_embed_size=source["vit3d_patch_embed_size"],
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(
        loading.get(k)
        for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    ):
        raise ValueError(f"Vision-only strict load failed: {loading}")
    vision.requires_grad_(False).eval().to(device)
    loader = processor_module.ImageLoader3D.from_pretrained(
        directory / "image_processor_3d", local_files_only=True
    )
    return vision, loader, loading


def pooled_features(tokens, grid=(24, 24, 24)):
    if tokens.shape != (grid[0] * grid[1] * grid[2], 2560):
        raise ValueError("Expected native24³projected2560Dvisiontokens")
    volume = tokens.float().reshape(*grid, 2560)
    rows = [volume.mean((0, 1, 2))]
    for z in range(2):
        for y in range(2):
            for x in range(2):
                rows.append(
                    volume[
                        z * 12 : (z + 1) * 12,
                        y * 12 : (y + 1) * 12,
                        x * 12 : (x + 1) * 12,
                    ].mean((0, 1, 2))
                )
    return torch.stack(rows)
