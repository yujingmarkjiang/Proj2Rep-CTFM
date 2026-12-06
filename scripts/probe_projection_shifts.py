"""Frozen-feature control for injected detector-row discontinuities versus uniform shifts."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from projection_encoder import HEIGHT, WIDTH, SCALE, ProjectionEncoder, bare_input
from prepare_projection_training import BANK, CHECKPOINT, RESULT
from ingest_ct_device import sha
from train_projection_encoder import SEED


def shifted(x, amplitude, phase):
    """Keep the same native central support for each member of the pair."""
    n, h, w = x.shape
    row = torch.arange(h, device=x.device)[None, :, None]
    col = torch.arange(4, w - 4, device=x.device)[None, None, :]
    amp = amplitude[:, None, None]
    offset = phase[:, None, None]
    rigid = col + amp
    stepped = col + amp * torch.where(((row + offset) // 8) % 2 == 0, 1, -1)
    return [x.gather(2, g.expand(n, h, w - 8)) for g in (rigid, stepped)]


@torch.inference_mode()
def sample(r, models, device):
    path = BANK / (r["patient"] + ".npz")
    if sha(path) != r["sha256"]:
        raise ValueError("Bank checksum mismatch")
    n = 32
    with np.load(path, allow_pickle=False) as bank:
        a = torch.from_numpy(bank["stored"][:n].astype(np.float32)).to(device)
        par = torch.from_numpy(bank["scale"][:n]).to(device)
        a = (a * par[:, 0, None, None] + par[:, 1, None, None]) / SCALE
    idx = torch.arange(n, device=device)
    mag = torch.tensor([1, 2, 4], device=device)[idx % 3]
    shifts = shifted(a, mag * torch.where(idx % 2 == 0, 1, -1), idx % 8)
    z = {name: [] for name in models}
    z["roughness"] = []
    for x in shifts:
        _, h, w = x.shape
        pad = torch.zeros((n, HEIGHT, WIDTH), device=device)
        pad[:, :h, :w] = x
        full = bare_input(
            pad, torch.full((n,), h, device=device), torch.full((n,), w, device=device)
        )
        
        dy = x.diff(dim=1).abs()
        dx = x.diff(dim=2).abs()
        z["roughness"].append(
            torch.stack(
                [
                    dy.mean((1, 2)),
                    dx.mean((1, 2)),
                    dy.square().mean((1, 2)),
                    dy.mean(2).amax(1),
                ],
                1,
            )
            .cpu()
            .numpy()
        )
        for name, model in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, embedding, _ = model(full)
            z[name].append(embedding.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in z.items()}, np.repeat([0, 1], n)


def main(expanded_comparison=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = "cuda:0"
    models = {
        "random": ProjectionEncoder().to(device).eval(),
        "learned": ProjectionEncoder().to(device).eval(),
    }
    st = torch.load(CHECKPOINT / "encoder.pt", map_location="cpu", weights_only=True)
    models["learned"].load_state_dict(st["state"])
    destination = RESULT
    if expanded_comparison:
        from expand_projection_data import (
            CHECKPOINT as expanded_weights,
            RESULT as expanded_results,
        )

        destination = expanded_results
        for arm in ("control", "expanded"):
            model = ProjectionEncoder().to(device).eval()
            weights = torch.load(
                expanded_weights / (arm + ".pt"), map_location="cpu", weights_only=True
            )
            model.load_state_dict(weights["state"])
            models[arm] = model
    records = json.loads((BANK / "manifest.json").read_text())["records"]
    summaries = {}
    probes = {}
    counts = {}
    for split in ["train", "validation", "test"]:
        xs = {name: [] for name in [*models, "roughness"]}
        ys = []
        ids = []
        vendors = []
        for r in (r for r in records if r["split"] == split):
            x, y = sample(r, models, device)
            for k, v in x.items():
                xs[k].append(v)
            ys.extend(y)
            ids.extend([r["patient"]] * len(y))
            vendors.extend([r["vendor"]] * len(y))
        y = np.array(ys)
        frame = pd.DataFrame({"patient": ids, "vendor": vendors, "label": y})
        counts[split] = {"patients": len(set(ids)), "paired_native_views": len(y) // 2}
        if expanded_comparison:
            xs["expanded_plus_roughness"] = [
                np.column_stack(
                    (np.concatenate(xs["expanded"]), np.concatenate(xs["roughness"]))
                )
            ]
        for name, values in xs.items():
            x = np.concatenate(values)
            if split == "train":
                probes[name] = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)
                ).fit(x, y)
            else:
                frame[name] = probes[name].predict_proba(x)[:, 1]
        if split != "train":
            frame.to_csv(destination / f"synthetic_shift_{split}.csv", index=False)
            per = pd.DataFrame(
                [
                    {
                        "vendor": vendor,
                        "patient": patient,
                        **{k: roc_auc_score(g.label, g[k]) for k in xs},
                    }
                    for (vendor, patient), g in frame.groupby(["vendor", "patient"])
                ]
            )
            summaries[split] = per[list(xs)].mean().to_dict()
            if expanded_comparison and split == "test":
                from train_expanded_projections import interval
                from expand_projection_data import write_json

                per.to_csv(
                    destination / "synthetic_shift_patient_auroc.csv", index=False
                )
                difference = (per.expanded_plus_roughness - per.roughness).to_numpy()
                write_json(
                    destination / "synthetic_shift_increment.json",
                    {
                        "patients": len(per),
                        "mean_paired_auroc_gain_over_roughness": float(
                            difference.mean()
                        ),
                        "vendor_stratified_patient_bootstrap_95pct": interval(
                            difference, per.vendor.to_numpy()
                        ),
                    },
                )
    (destination / "synthetic_shift_metrics.json").write_text(
        json.dumps(
            {
                "counts": counts,
                "task": "Known injected row-block shifts versus matched uniform translation; no labeled patient movement",
                "mean_within_patient_auroc": summaries,
            },
            indent=2,
        )
        + "\n"
    )
    print(summaries, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expanded-comparison", action="store_true")
    main(ap.parse_args().expanded_comparison)
