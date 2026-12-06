"""Score a single examination with a fitted experimental fine-grid probe."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit


def scan_features(regions, position, projection, offset):
    """Build features using neighbouring cells and slabs of one examination."""
    regions = np.asarray(regions, dtype=np.float32)
    position = np.asarray(position)
    if (
        regions.ndim != 3
        or regions.shape[1:] != (64, 512)
        or position.shape != (len(regions),)
    ):
        raise ValueError(
            "Expected 64 cells × 512 channels per slab and one position per slab"
        )
    if (
        len(regions) == 0
        or not np.isfinite(regions).all()
        or not np.isfinite(position).all()
    ):
        raise ValueError("Expected a complete examination with finite inputs")
    if len(np.unique(position)) != len(position):
        raise ValueError("Slab positions must be distinct")
    order = np.argsort(position)
    pc = (regions.reshape(-1, 512) @ projection + offset).reshape(-1, 8, 8, 32)[order]
    local = pc[..., :16]
    neighbours = np.zeros_like(local)
    counts = np.zeros((8, 8), dtype=np.float32)
    for axis in (1, 2):
        neighbours.swapaxes(1, axis)[:, 1:] += local.swapaxes(1, axis)[:, :-1]
        neighbours.swapaxes(1, axis)[:, :-1] += local.swapaxes(1, axis)[:, 1:]
        counts.swapaxes(0, axis - 1)[1:] += 1
        counts.swapaxes(0, axis - 1)[:-1] += 1
    within = local - neighbours / counts[None, :, :, None]
    axial = np.zeros_like(local)
    if len(local) > 1:
        axial[0] = local[0] - local[1]
        axial[-1] = local[-1] - local[-2]
        axial[1:-1] = local[1:-1] - (local[:-2] + local[2:]) * 0.5
    coords = np.indices((8, 8), dtype=np.float32).transpose(1, 2, 0)
    design = np.concatenate(
        (pc, within, axial, np.broadcast_to(coords, (*pc.shape[:-1], 2))), axis=-1
    )
    return design[np.argsort(order)].reshape(-1, design.shape[-1])


def tree_scores(design, weights):
    """Raw values of each tree already contain the training shrinkage."""
    current = np.full(len(design), weights["intercept"].item(), dtype=np.float64)
    rows = np.arange(len(design))
    for tree in weights["nodes"]:
        index = np.zeros(len(rows), dtype=np.intp)
        while True:
            active = ~tree["is_leaf"][index].astype(bool)
            if not active.any():
                break
            nodes = tree[index[active]]
            value = design[rows[active], nodes["feature_idx"]]
            index[active] = np.where(
                value <= nodes["num_threshold"], nodes["left"], nodes["right"]
            )
        current += tree["value"][index]
    return expit(current)


def predict_scan(regions, position, weights):
    design = scan_features(regions, position, weights["projection"], weights["offset"])
    return tree_scores(design, weights).reshape(-1, 8, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        raise ValueError("Input and output must use distinct paths")
    with np.load(args.input) as scan, np.load(args.weights) as weights:
        scores = predict_scan(scan["regions"], scan["z0"], weights)
        with args.out.open("wb") as file:
            np.savez_compressed(
                file, scores=scores, z0=scan["z0"], grid=8, task=weights["task"]
            )


if __name__ == "__main__":
    main()
