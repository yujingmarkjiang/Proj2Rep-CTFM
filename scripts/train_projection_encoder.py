"""Train on full-dose chest detector views, select on patients and evaluate one frozen checkpoint."""

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ingest_ct_device import sha
from prepare_projection_training import BANK, CHECKPOINT, RESULT
from projection_encoder import HEIGHT, WIDTH, SCALE, ProjectionEncoder, masked_inputs

SEED = 73294
MASKS = ((6, 16), (8, 24), (10, 32), (12, 40))
NAMES = ["learned", "vertical", "horizontal", "distance_weighted"]


class Bank:
    def __init__(self, split, device, bank_path=BANK, region=None):
        records = json.loads((bank_path / "manifest.json").read_text())["records"]
        chosen = [r for r in records if r["split"] == split and (region is None or r.get("region") == region)]
        n = sum(r["shape"][0] for r in chosen)
        self.data = torch.zeros((n, HEIGHT, WIDTH), dtype=torch.float32, device=device)
        metadata = []
        self.patients = []
        self.vendors = []
        start = 0
        for r in chosen:
            path = bank_path / (r["patient"] + ".npz")
            if sha(path) != r["sha256"]:
                raise ValueError("Damaged projection bank")
            with np.load(path, allow_pickle=False) as f:
                v = torch.from_numpy(f["stored"].astype(np.float32)).to(device)
                count, h, w = v.shape
                if h > HEIGHT or w > WIDTH:
                    raise ValueError("Unsupported detector shape")
                scale = torch.from_numpy(f["scale"]).to(device)
                v = (v * scale[:, 0, None, None] + scale[:, 1, None, None]) / SCALE
                self.data[start : start + count, :h, :w] = v
                metadata.extend((h, w, float(phi)) for phi in f["angle"])
            self.patients.extend([r["patient"]] * count)
            self.vendors.extend([r["vendor"]] * count)
            start += count
        self.meta = torch.tensor(metadata, device=device)
        self.patients = np.array(self.patients)
        self.vendors = np.array(self.vendors)

    def batch(self, ix):
        m = self.meta[ix]
        phase = 2 * m[:, 2]
        return (
            self.data[ix],
            m[:, 0],
            m[:, 1],
            torch.stack([phase.cos(), phase.sin()], dim=1),
        )


def forward(model, bank, indices, generator, size):
    x, rows, cols, angle = bank.batch(indices)
    inp, mask, v, h = masked_inputs(x, rows, cols, generator, size)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _, angle_pred = model(inp)
    count = mask.sum((1, 2))
    errors = []
    for y in (pred, v, h, inp[:, 0]):
        errors.append((((y - x) * SCALE).square() * mask).sum((1, 2)) / count)
    angle_loss = (angle_pred - angle).square().mean(1)
    
    loss = errors[0].mean() + 0.005 * angle_loss.mean()
    arg = torch.atan2(angle_pred[:, 1], angle_pred[:, 0])
    target = torch.atan2(angle[:, 1], angle[:, 0])
    deg = torch.atan2((arg - target).sin(), (arg - target).cos()).abs() * (90 / math.pi)
    return loss, torch.stack([*errors, deg], 1).detach()


@torch.inference_mode()
def evaluate(model, bank, rank, world, batch, seed=131):
    model.eval()
    
    indices = np.arange(rank, len(bank.data), world)
    all_values = []
    for index, size in enumerate(MASKS):
        rng = torch.Generator(device=bank.data.device).manual_seed(
            seed + rank + 1000 * index
        )
        values = []
        for j in range(0, len(indices), batch):
            ix = indices[j : j + batch]
            _, value = forward(model, bank, ix, rng, size)
            values.append(value.cpu().numpy())
        all_values.append(np.concatenate(values))
    avg = np.mean(all_values, axis=0, dtype=np.float64)
    return pd.DataFrame(avg, columns=NAMES + ["angle_mae_deg"]).assign(
        patient=bank.patients[indices], vendor=bank.vendors[indices]
    )


def patient_scores(frame):
    by = frame.groupby(["vendor", "patient"]).mean()
    by[NAMES] = np.sqrt(by[NAMES])
    return by


def init():
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    return rank, world


def gather(frame, world):
    if world == 1:
        return frame
    all_frames = [None] * world
    dist.all_gather_object(all_frames, frame)
    return pd.concat(all_frames, ignore_index=True)


def train(args, rank, world):
    train = Bank("train", rank)
    val = Bank("validation", rank)
    if set(train.patients) & set(val.patients):
        raise ValueError("Participant overlap")
    model = ProjectionEncoder().cuda()
    net = (
        DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
        if world > 1
        else model
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, weight_decay=0.01, fused=True)
    steps = math.ceil(len(train.data) / (args.batch * world))
    step = 0
    best = math.inf
    history = []
    start = time.monotonic()
    if rank == 0:
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        RESULT.mkdir(parents=True, exist_ok=True)
        print(
            "fit/validation views",
            len(train.data),
            len(val.data),
            "world",
            world,
            flush=True,
        )
    for epoch in range(args.epochs + 1):
        if epoch:
            net.train()
            order = np.random.default_rng(SEED + epoch).permutation(len(train.data))
            generator = torch.Generator(device=train.data.device).manual_seed(
                SEED + epoch * world + rank
            )
            for k, chunk in enumerate(np.array_split(order, steps)):
                step += 1
                opt.param_groups[0]["lr"] = (
                    0.0004
                    * min(1, step / 80)
                    * (
                        0.05
                        + 0.95
                        * 0.5
                        * (1 + math.cos(math.pi * step / (args.epochs * steps)))
                    )
                )
                opt.zero_grad(set_to_none=True)
                loss, _ = forward(
                    net,
                    train,
                    chunk[rank::world],
                    generator,
                    MASKS[(k + epoch) % len(MASKS)],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
        if epoch % args.check_every and epoch != args.epochs:
            continue
        scores = patient_scores(
            gather(evaluate(model, val, rank, world, args.batch), world)
        )
        means = scores.mean().to_dict()
        if not all(math.isfinite(v) for v in means.values()):
            raise ValueError("Nonfinite validation metrics")
        if rank == 0:
            row = {
                "epoch": epoch,
                "step": step,
                "elapsed_s": time.monotonic() - start,
                **means,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            (RESULT / "learning_curve.json").write_text(
                json.dumps(history, indent=2) + "\n"
            )
            if epoch and means["learned"] < best:
                best = means["learned"]
                tmp = CHECKPOINT / "encoder.tmp"
                torch.save(
                    {
                        "state": model.state_dict(),
                        "epoch": epoch,
                        "step": step,
                        "selection": "minimum validation mean patient masked RMSE",
                        "validation_rmse": best,
                        "seed": SEED,
                        "manifest_sha256": sha(BANK / "manifest.json"),
                        "mask_sizes": MASKS,
                        "world": world,
                        "batch_per_gpu": args.batch,
                    },
                    tmp,
                )
                tmp.replace(CHECKPOINT / "encoder.pt")


def test(args, rank, world):
    bank = Bank("test", rank)
    model = ProjectionEncoder().cuda()
    untrained = patient_scores(
        gather(evaluate(model, bank, rank, world, args.batch), world)
    )
    state = torch.load(CHECKPOINT / "encoder.pt", map_location="cpu", weights_only=True)
    if state["manifest_sha256"] != sha(BANK / "manifest.json"):
        raise ValueError("Evaluation source differs from fitting manifest")
    model.load_state_dict(state["state"])
    scores = patient_scores(
        gather(evaluate(model, bank, rank, world, args.batch), world)
    )
    if rank == 0:
        scores["untrained_rmse"] = untrained.learned
        scores["untrained_angle_deg"] = untrained.angle_mae_deg
        scores.to_csv(RESULT / "test_patients.csv")
        summary = {
            "patients": len(scores),
            "views": len(bank.data),
            "selected_epoch": state["epoch"],
            "encoder_sha256": sha(CHECKPOINT / "encoder.pt"),
            "parameters": sum(p.numel() for p in model.parameters()),
            "patient_mean": scores.mean().to_dict(),
            "by_vendor": scores.groupby(level=0).mean().to_dict("index"),
        }
        rng = np.random.default_rng(712)
        diff = {}
        for name in ["vertical", "horizontal", "distance_weighted", "untrained_rmse"]:
            v = (scores.learned - scores[name]).to_numpy()
            by_vendor = [
                v[scores.index.get_level_values(0) == vendor]
                for vendor in scores.index.levels[0]
            ]
            draws = np.concatenate(
                [rng.choice(g, (10000, len(g)), replace=True) for g in by_vendor],
                axis=1,
            ).mean(1)
            diff[name] = {
                "rmse_difference": float(v.mean()),
                "patient_bootstrap_95pct": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        summary["paired"] = diff
        (RESULT / "test_metrics.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "test"])
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--check-every", type=int, default=3)
    a = p.parse_args()
    rank, world = init()
    (train if a.stage == "fit" else test)(a, rank, world)
    if world > 1:
        dist.destroy_process_group()
