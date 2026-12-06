#!/usr/bin/env python3
'Frozen nnFoundation image features from all native-resolution CT tiles.'

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/pretrained/nnfoundation_vit"
META = ROOT / "metadata/models_sources/nnfoundation_vit"
REVISION = "c691f2115140458ec64017712eb8ebbc8dde6ae4"
CHECKPOINT_SHA = "022ad18fc38885f6591f1e10c44e98d154019db92ca90f78f796f882013600ac"
PATCH = 192
TOKEN_PATCH = 8
CHANNELS = 1056


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def frozen_digest(model):
    digest = hashlib.sha256()
    counts = {}
    for kind, entries in [
        ("parameter", model.named_parameters(remove_duplicate=False)),
        ("buffer", model.named_buffers(remove_duplicate=False)),
    ]:
        counts[kind] = 0
        for name, tensor in entries:
            digest.update(
                f"{kind}:{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode()
            )
            data = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
            digest.update(memoryview(data))
            counts[kind] += 1
    return {"sha256": digest.hexdigest(), "tensor_counts": counts}


def load_encoder(device):
    
    runtime = str(META / "runtime")
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    from dynamic_network_architectures.building_blocks.eva import Eva
    from dynamic_network_architectures.building_blocks.patch_encode_decode import (
        PatchEmbed,
    )

    class FrozenEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_projection = PatchEmbed((8, 8, 8), 1, CHANNELS)
            self.eva = Eva(
                embed_dim=CHANNELS,
                depth=40,
                num_heads=16,
                ref_feat_shape=(24, 24, 24),
                
                
                
                
                patch_drop_rate=0,
                drop_path_rate=0,
                attn_drop_rate=0,
                init_values=0.1,
                scale_attn_inner=True,
            )

        def forward(self, pixels):
            tokens = (
                self.down_projection(pixels).flatten(2).transpose(1, 2).contiguous()
            )
            tokens, kept = self.eva(tokens)
            if kept is not None or tokens.shape[1:] != (13824, CHANNELS):
                raise ValueError(
                    "Frozen encoder must retain the full24cubed token grid"
                )
            return tokens

    checkpoint = MODEL / "checkpoint_final.pth"
    if checkpoint.stat().st_size != 2697595195 or sha256(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("Pinned nnFoundation checkpoint checksum mismatch")
    original = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = original["network_weights"]
    selected = {
        name: value
        for name, value in state.items()
        if name.startswith(("down_projection.", "eva."))
    }
    model = FrozenEncoder()
    model.load_state_dict(selected, strict=True)
    if any(not torch.equal(model.state_dict()[k], v) for k, v in selected.items()):
        raise AssertionError("A selected image tensor differs from the source")
    info = {
        "repo": "MIC-DKFZ/nnFoundationViT",
        "revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "checkpoint_tensor_elements": sum(v.numel() for v in state.values()),
        "selected_state_elements": sum(v.numel() for v in selected.values()),
        "visual_parameters": sum(p.numel() for p in model.parameters()),
        "buffer_elements": sum(b.numel() for b in model.buffers()),
        "excluded_MAE_tensors": len(state) - len(selected),
        "selected_vision_tensors": len(selected),
        "strict_load": True,
        "all_selected_tensors_exact_source_match": True,
        "fused_SDPA_blocks": sum(bool(b.attn.fused_attn) for b in model.eva.blocks),
        "training_only_dropout_disabled": True,
    }
    model.requires_grad_(False).eval().to(device)
    return model, info


def axis_starts(length, patch=PATCH):
    if type(length) is not int or length < patch:
        raise ValueError("Tiling axis must already be padded to at least one patch")
    count = math.ceil(length / patch)
    return np.rint(np.linspace(0, length - patch, count)).astype(int).tolist()


def prepare_hu_volume(path):
    """Permutation/flips preserve native voxels; spacing is never resampled."""
    image = nib.load(path)
    original_orientation = nib.orientations.io_orientation(image.affine)
    target_orientation = nib.orientations.axcodes2ornt(("L", "P", "S"))
    transform = nib.orientations.ornt_transform(
        original_orientation, target_orientation
    )
    oriented = image.as_reoriented(transform)
    
    pixels = np.asanyarray(oriented.dataobj).transpose(2, 1, 0).astype(np.float32)
    if pixels.ndim != 3 or not np.isfinite(pixels).all():
        raise ValueError("Expected finite three-dimensional physical HU pixels")
    shape = tuple(int(n) for n in pixels.shape)
    mean, std = (
        float(pixels.mean(dtype=np.float64)),
        float(pixels.std(dtype=np.float64)),
    )
    if std < 1e-8:
        raise ValueError("Constant native CT has no meaningful z-score variation")
    pixels -= mean
    pixels /= std
    padding = tuple(
        (max(0, PATCH - n) // 2, max(0, PATCH - n) - max(0, PATCH - n) // 2)
        for n in shape
    )
    pixels = np.pad(pixels, padding, mode="constant", constant_values=0)
    starts = [axis_starts(int(n)) for n in pixels.shape]
    tiles = list(itertools.product(*starts))
    coverage = np.zeros(pixels.shape, dtype=np.uint8)
    for z, y, x in tiles:
        coverage[z : z + PATCH, y : y + PATCH, x : x + PATCH] += 1
    if (coverage == 0).any():
        raise AssertionError("Native tiling left uncovered source voxels")
    inverse = 1 / coverage.astype(np.float32)
    valid = np.zeros(pixels.shape, dtype=bool)
    valid[tuple(slice(a, a + n) for n, (a, _) in zip(shape, padding, strict=True))] = (
        True
    )
    inverse *= valid
    details = {
        "native_zyx_shape": list(shape),
        "padded_zyx_shape": list(pixels.shape),
        "padding_before_zyx": [p[0] for p in padding],
        "spacing_zyx_mm": nib.affines.voxel_sizes(oriented.affine)[::-1].tolist(),
        "reoriented_affine_RAS_world": oriented.affine.tolist(),
        "mean_hu": mean,
        "std_hu": std,
        "normalization": "full-native-volume z-score; padding is zero after normalization",
        "resampling": False,
        "reorientation": "noninterpolating native voxel permutation/flips to LPS, then ZYX array order",
        "tile_count": len(tiles),
        "tile_starts_padded_zyx": [list(t) for t in tiles],
        "all_source_voxels_covered": True,
        "maximum_overlap": int(coverage.max()),
    }
    return pixels, inverse, details


def tile_pooling_weights(inverse, start, original_shape, pad_before):
    z, y, x = start
    voxel_weights = inverse[z : z + PATCH, y : y + PATCH, x : x + PATCH]
    weights = (
        voxel_weights.reshape(24, 8, 24, 8, 24, 8).mean(axis=(1, 3, 5)).reshape(-1)
    )
    coordinates = np.stack(
        np.meshgrid(
            *[
                np.arange(24) * 8 + 3.5 + offset - padding
                for offset, padding in zip(start, pad_before, strict=True)
            ],
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    groups = (coordinates >= np.asarray(original_shape)[None] / 2).astype(int)
    region = groups[:, 0] * 4 + groups[:, 1] * 2 + groups[:, 2]
    pooled = np.zeros((9, 13824), dtype=np.float32)
    pooled[0] = weights
    for i in range(8):
        pooled[i + 1] = weights * (region == i)
    return pooled


@torch.no_grad()
def extract_case(model, record, device, batch_size=2):
    path = ROOT / record["nifti_path"]
    if sha256(path) != record["nifti_sha256"]:
        raise ValueError("Native NIfTI checksum changed")
    begun = time.perf_counter()
    pixels, inverse, details = prepare_hu_volume(path)
    tiles = details["tile_starts_padded_zyx"]
    summed = torch.zeros(9, CHANNELS, device=device, dtype=torch.float32)
    denominator = torch.zeros(9, device=device, dtype=torch.float32)
    for index in range(0, len(tiles), batch_size):
        selected = tiles[index : index + batch_size]
        real_count = len(selected)
        selected = selected + [selected[-1]] * (batch_size - real_count)
        images = np.stack(
            [
                pixels[z : z + PATCH, y : y + PATCH, x : x + PATCH]
                for z, y, x in selected
            ]
        )
        weights = np.stack(
            [
                tile_pooling_weights(
                    inverse,
                    t,
                    details["native_zyx_shape"],
                    details["padding_before_zyx"],
                )
                for t in selected
            ]
        )
        weights[real_count:] = 0
        images = torch.from_numpy(images[:, None]).to(device)
        weight_tensor = torch.from_numpy(weights).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model(images)
        if not torch.isfinite(tokens).all():
            raise ValueError("Nonfinite frozen spatial tokens")
        summed += torch.bmm(weight_tensor, tokens.float()).sum(0)
        denominator += weight_tensor.sum((0, 2))
    if (denominator <= 0).any():
        raise ValueError("An octant has no native feature support")
    features = (summed / denominator[:, None]).cpu().numpy()
    if features.shape != (9, CHANNELS) or not np.isfinite(features).all():
        raise ValueError("Invalid pooled nnFoundation features")
    expected = np.prod(details["native_zyx_shape"]) / 512
    if not np.isclose(float(denominator[0]), expected, rtol=1e-5):
        raise AssertionError("Inverse-overlap weights failed native-voxel conservation")
    return features, {
        "patient_id": record["patient_id"],
        "nifti_sha256": record["nifti_sha256"],
        "preprocessing": details,
        "effective_pool_weights": denominator.cpu().tolist(),
        "extraction_seconds": time.perf_counter() - begun,
        "all_finite": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "results/nnfoundation_encoder/native_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/encoder_benchmark/features/nnfoundation_vit",
    )
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-patients", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 4 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Use batch1..4 and a valid shard")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    manifest = json.loads(args.manifest.read_text())
    all_rows = sorted(manifest["records"], key=lambda r: r["patient_id"])
    if len({r["patient_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate native patient IDs")
    rows = all_rows[args.shard_index :: args.num_shards]
    if args.max_patients:
        rows = rows[: args.max_patients]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "shards" / f"shard_{args.shard_index}.json"
    if output.exists() and not args.resume:
        raise FileExistsError("Preserve existing features or request resume")
    model, info = load_encoder(device)
    before = frozen_digest(model)
    records = []
    begun = time.perf_counter()
    for row in rows:
        destination = args.output_dir / f"{row['patient_id']}.npy"
        receipt = args.output_dir / f"{row['patient_id']}.json"
        if args.resume and destination.exists() and receipt.exists():
            result = json.loads(receipt.read_text())
            if sha256(destination) != result["features_sha256"]:
                raise ValueError("Existing feature checksum changed")
        else:
            features, result = extract_case(model, row, device, args.batch_size)
            np.save(destination, features.reshape(-1), allow_pickle=False)
            global_path = destination.with_name(destination.stem + "_global.npy")
            np.save(global_path, features[0], allow_pickle=False)
            result.update(
                features_path=str(destination.relative_to(ROOT)),
                features_sha256=sha256(destination),
                global_features_path=str(global_path.relative_to(ROOT)),
                global_features_sha256=sha256(global_path),
                features_dim=9504,
                global_features_dim=1056,
            )
            save(receipt, result)
        records.append(result)
        print(
            json.dumps(
                {
                    "shard": args.shard_index,
                    "complete": len(records),
                    "total": len(rows),
                    "patient_id": row["patient_id"],
                    "seconds": time.perf_counter() - begun,
                }
            ),
            flush=True,
        )
    after = frozen_digest(model)
    if before != after or any(
        p.requires_grad or p.grad is not None for p in model.parameters()
    ):
        raise AssertionError(
            "Frozen nnFoundation weights, buffers or gradients changed"
        )
    report = {
        "status": "passed_frozen_native_extraction",
        **info,
        "records": records,
        "patients": len(records),
        "source_manifest_sha256": sha256(args.manifest),
        "script_sha256": sha256(__file__),
        "frozen_before": before,
        "frozen_after": after,
        "frozen_state_unchanged": True,
        "trainable_encoder_parameters": 0,
        "clinical_outcomes_read": False,
        "text_or_patient_ids_used_as_features": False,
        "features_dim": 9504,
        "global_features_dim": 1056,
        "pooling": "inverse-native-voxel-overlap weighted global plus eight fixed source LPS octants",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "timm": importlib.metadata.version("timm"),
        "runtime_timm_source": str(META / "runtime/timm"),
        "batch_size": args.batch_size,
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
        "elapsed_seconds": time.perf_counter() - begun,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    save(output, report)


if __name__ == "__main__":
    main()
