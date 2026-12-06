"""Patient-paired masked pretraining restricted to NHANES III and the first modern cycle."""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from prepare_spiro_pretraining import DATA, ROOT
from spiro_encoder import SpirometryEncoder

CHECKPOINT = ROOT / "checkpoints/spiro_encoder_v1"
RESULT = ROOT / "results/spiro_encoder_v1"
SEED = 4197


def load_training():
    
    
    p = ROOT / "data/raw/public/nhanes_spiro/2007-2008/SPX_E.xpt"
    spx = pd.read_sas(p, format="xport")
    excluded = spx.loc[spx.SPDBRONC == 1, "SEQN"].to_numpy(dtype=int)
    data = []
    keys = []
    for source in ("nhanes3", "E"):
        with np.load(DATA / f"{source}.npz") as bank:
            keep = (
                np.ones(len(bank["ids"]), bool)
                if source == "nhanes3"
                else ~np.isin(bank["ids"], excluded)
            )
            data.append(bank["x"][keep])
            ids = bank["ids"][keep] + (1000000 if source == "E" else 0)
            keys.append(ids)
    ids, starts, counts = np.unique(
        np.concatenate(keys), return_index=True, return_counts=True
    )
    
    rng = np.random.default_rng(SEED)
    val = np.zeros(len(ids), bool)
    for old in (True, False):
        idx = np.flatnonzero((ids < 1000000) == old)
        val[rng.choice(idx, len(idx) // 20, replace=False)] = True
    return np.concatenate(data), ids, starts, counts, val


def batches(indices, starts, counts, epoch, batch, rank, world):
    rng = np.random.default_rng(SEED + epoch)
    perm = rng.permutation(indices)
    for chunk in np.array_split(perm, max(1, len(perm) // (batch * world))):
        mine = chunk[rank::world]
        n = counts[mine]
        a = rng.integers(n)
        b = (a + 1 + rng.integers(np.maximum(n - 1, 1))) % n
        yield np.r_[starts[mine] + a, starts[mine] + b]


def main(args):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model = SpirometryEncoder().cuda()
    net = DistributedDataParallel(model, device_ids=[rank]) if world > 1 else model
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.04, fused=True)
    x, ids, starts, counts, val = load_training()
    x = torch.from_numpy(x).cuda()
    train = np.flatnonzero(~val)
    held = np.flatnonzero(val)
    best = float("inf")
    history = []
    step = 0
    nsteps = max(1, len(train) // (args.batch * world))
    cfg = {"width": 192, "depth": 6, "heads": 6}
    if rank == 0:
        RESULT.mkdir(parents=True, exist_ok=True)
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "source": np.where(ids < 1000000, "nhanes3", "E"),
                "seqn": ids % 1000000,
                "curves": counts,
                "partition": np.where(val, "monitor", "pretrain"),
            }
        ).to_csv(RESULT / "patients.csv", index=False)
    for epoch in range(args.epochs + 1):
        for evaluating in [True] if epoch == 0 else [False, True]:
            subset = held if evaluating else train
            net.train(not evaluating)
            gen = torch.Generator(device="cuda").manual_seed(
                SEED + rank + (0 if evaluating else epoch * world)
            )
            total = torch.zeros(4, device="cuda")
            for idx in batches(
                subset,
                starts,
                counts,
                0 if evaluating else epoch,
                args.batch,
                rank,
                world,
            ):
                wave = x[torch.as_tensor(idx, device="cuda")]
                mask = torch.rand((len(wave), 32), generator=gen, device="cuda") < 0.45
                if not evaluating:
                    step += 1
                    phase = step / (nsteps * args.epochs)
                    opt.param_groups[0]["lr"] = (
                        0.0005
                        * min(step / 50.0, 1.0)
                        * (0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2)
                    )
                    opt.zero_grad(set_to_none=True)
                with (
                    torch.set_grad_enabled(not evaluating),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    rec, con, top1 = net(wave, mask)
                    loss = rec + 0.12 * con
                if not evaluating:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                total += torch.stack(
                    [rec.detach(), con.detach(), top1.detach(), rec.new_ones(())]
                ) * (len(idx) // 2)
            if world > 1:
                dist.all_reduce(total)
            score = (total[:3] / total[3]).tolist()
            if not all(math.isfinite(v) for v in score):
                raise ValueError("Nonfinite pretraining objective")
            if rank == 0:
                row = {
                    "epoch": epoch,
                    "phase": "monitor" if evaluating else "train",
                    "masked_mse": score[0],
                    "pair_cross_entropy": score[1],
                    "pair_top1": score[2],
                    "optimizer_steps": step,
                }
                history.append(row)
                print(json.dumps(row), flush=True)
                if evaluating and epoch and score[0] + 0.12 * score[1] < best:
                    best = score[0] + 0.12 * score[1]
                    tmp = CHECKPOINT / "encoder.tmp"
                    torch.save(
                        {
                            "config": cfg,
                            "state": model.state_dict(),
                            "epoch": epoch,
                            "step": step,
                        },
                        tmp,
                    )
                    tmp.replace(CHECKPOINT / "encoder.pt")
                if evaluating:
                    (RESULT / "learning_curve.json").write_text(
                        json.dumps(history, indent=2) + "\n"
                    )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument(
        "--batch", type=int, default=128, help="Patients per GPU, two views per patient"
    )
    main(p.parse_args())
