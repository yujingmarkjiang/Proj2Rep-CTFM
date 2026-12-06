"""Export patient-level embeddings and repeatability features from baseline curves."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from copd_curve_model import digest
from prepare_spiro_pretraining import DATA, FEATURES
from spiro_encoder import SpirometryEncoder
from train_spiro_encoder import CHECKPOINT, SEED

EMBED = [f"embedding_{i:03}" for i in range(192)]
SHAPE = [*FEATURES, *[f"iqr_{name}" for name in FEATURES]]


def load_encoder(device, untrained=False):
    state = torch.load(CHECKPOINT / "encoder.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(SEED)
    m = SpirometryEncoder(**state["config"])
    if not untrained:
        m.load_state_dict(state["state"])
    return m.eval().to(device)


@torch.inference_mode()
def encode(model, x, device):
    return np.concatenate(
        [
            model.embed(torch.from_numpy(a).to(device)).cpu().numpy()
            for a in np.array_split(x, max(1, (len(x) + 511) // 512))
        ]
    )


def summarize(z, features):
    return np.r_[
        np.median(z, axis=0),
        np.median(features, axis=0),
        np.subtract(*np.percentile(features, [75, 25], axis=0)),
    ]


def export(s, device, untrained):
    torch.set_float32_matmul_precision("highest")
    model = load_encoder(device, untrained)
    with np.load(DATA / f"{s}.npz") as bank:
        x = bank["x"]
        ids = bank["ids"]
        feat = bank["features"]
    z = encode(model, x, device)
    unique, starts, counts = np.unique(ids, return_index=True, return_counts=True)
    values = [
        summarize(z[i : i + n], feat[i : i + n])
        for i, n in zip(starts, counts, strict=True)
    ]
    frame = pd.DataFrame(values, columns=EMBED + SHAPE, index=unique)
    path = DATA / f"{s}_{'random' if untrained else 'learned'}.csv"
    frame.to_csv(path, index_label="seqn")
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "encoder_sha256": digest(CHECKPOINT / "encoder.pt"),
                "random_control": untrained,
                "seed": SEED,
                "bank_sha256": digest(DATA / f"{s}.npz"),
                "features_sha256": digest(path),
            },
            indent=2,
        )
        + "\n"
    )
    print(s, path.name, frame.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cycle", choices=list("EFG"), required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--random", action="store_true")
    args = p.parse_args()
    export(args.cycle, args.device, args.random)
