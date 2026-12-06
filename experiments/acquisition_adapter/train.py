"""Fit four acquisition-specific residual readouts per ten-patient support draw."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import fewshot_adaptation as fs

OUT = ROOT / "results/acquisition_adapter_v1"
STRIDES = [1, 2, 4, 8]
PENALTIES = [0.1, 1.0, 10.0, 100.0, None]
GROUPS = {10: "GE", 11: "Siemens"}
REGIONS = {"C": "chest", "L": "abdomen"}


def mode_conditions(stride):
    return (
        [c for c in fs.STRESS_CONDITIONS if c.startswith("dose_")]
        if stride == 1
        else [f"views_{stride}"]
    )


def load_training(patient, conditions, device):
    path = ROOT / "results/raw_encoder_lomo12_stress/patients" / f"{patient}.npz"
    with np.load(path) as data:
        x = np.concatenate([data[f"raw_{c}"] for c in conditions])
        y = np.tile(data["image_full"], (len(conditions), 1))
    if (
        x.shape != y.shape
        or x.shape[1] != 512
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(f"invalid features for {patient}")
    return tuple(torch.as_tensor(a, device=device, dtype=torch.float64) for a in (x, y))


def ridge_path(samples, penalties):
    x, y = [torch.cat(a, dim=0) for a in zip(*samples)]
    weights = torch.cat(
        [x.new_full((len(a), 1), 1 / (len(samples) * len(a))) for a, _ in samples]
    )
    mu_x, mu_y = (weights * x).sum(0), (weights * y).sum(0)
    scale = ((y - mu_y).square() * weights).sum(0).sqrt()
    scale = scale.clamp_min(scale.median().clamp_min(1e-8) * 0.01)
    bias = mu_y - mu_x
    z = (x - mu_x) / scale
    residual = (y - x - bias) / scale
    weighted = z.T * weights.T
    gram, rhs = weighted @ z, weighted @ residual
    identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    matrices = []
    for penalty in penalties:
        if penalty is None:
            matrices.append(torch.zeros_like(gram))
        else:
            chol = torch.linalg.cholesky(gram + penalty * identity)
            coef = torch.cholesky_solve(rhs, chol)
            matrices.append(coef * scale[None, :] / scale[:, None])
    return mu_x, bias, scale, matrices


def fit_mode(samples):
    losses = np.zeros(len(PENALTIES))
    for fold in range(5):
        fit_data = [pair for i, pair in enumerate(samples) if i % 5 != fold]
        val_data = [pair for i, pair in enumerate(samples) if i % 5 == fold]
        center, bias, scale, matrices = ridge_path(fit_data, PENALTIES)
        for k, matrix in enumerate(matrices):
            for x, y in val_data:
                error = (x + bias + (x - center) @ matrix - y) / scale
                losses[k] += error.square().mean().item() / len(samples)
    best = int(losses.argmin())
    center, bias, _, matrices = ridge_path(samples, [PENALTIES[best]])
    return tuple(
        a.to(torch.float32).cpu().numpy() for a in (center, bias, matrices[0])
    ), {
        "selected_penalty": PENALTIES[best],
        "penalties": PENALTIES,
        "grouped_cv_mse": losses.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=GROUPS)
    parser.add_argument("letter", choices=REGIONS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fold, letter = args.fold, args.letter
    fs.set_version(12)
    design = fs.design()[str(fold)]
    out = OUT / "heads"
    out.mkdir(exist_ok=True, parents=True)
    source = ROOT / f"checkpoints/raw_encoder_lomo12/fold{fold}.pt"
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    for draw in range(2):
        ids = sorted(p for p in design["adapt"][f"10_{draw}"] if p.startswith(letter))
        if len(set(ids)) != 10 or set(ids) & set(design["common"][letter]):
            raise ValueError("invalid calibration group")
        arrays = {key: [] for key in ("input_mean", "bias", "matrix")}
        history = {}
        for stride in STRIDES:
            samples = [
                load_training(p, mode_conditions(stride), args.device) for p in ids
            ]
            fitted, history[str(stride)] = fit_mode(samples)
            for key, value in zip(arrays, fitted, strict=True):
                arrays[key].append(value)
        name = f"{GROUPS[fold]}_{REGIONS[letter]}_draw{draw}"
        meta = {
            "manufacturer": GROUPS[fold],
            "region": REGIONS[letter],
            "draw": draw,
            "support": ids,
            "base_checkpoint": str(source.relative_to(ROOT)),
            "sha256": source_hash,
            "validation": history,
        }
        path = out / f"{name}.npz"
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(
                stream, **arrays, view_strides=STRIDES, metadata=json.dumps(meta)
            )
        path.with_suffix(".tmp").replace(path)
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            name, [(k, v["selected_penalty"]) for k, v in history.items()], flush=True
        )


if __name__ == "__main__":
    main()
