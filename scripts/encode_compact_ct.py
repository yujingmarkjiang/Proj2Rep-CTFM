#!/usr/bin/env python3
"""Extract exact frozen NV-Reason9-token features from a physical-HU NIfTI CT."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from compact_nv_vision import load_vision, pooled_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    vision, loader, loading = load_vision(args.model_dir, args.device)
    pixels = (
        loader.load_image(str(args.input.resolve()), anatomy_region="chest")
        .unsqueeze(0)
        .to(args.device, dtype=torch.bfloat16)
    )
    if pixels.shape != (1, 1, 192, 192, 192) or not torch.isfinite(pixels).all():
        raise ValueError("Invalid native CT input")
    with torch.inference_mode():
        features = pooled_features(vision(pixels)).float().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, features)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "shape": list(features.shape),
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "strict_loading": not any(loading.values()),
                "image_encoder_parameters": sum(p.numel() for p in vision.parameters()),
                "full_language_model_loaded": False,
            }
        )
    )


if __name__ == "__main__":
    main()
