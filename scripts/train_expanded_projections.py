"""Compare equal-budget continuation with original and expanded TCIA sampling."""

import argparse
import math

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from expand_projection_data import BANK, CHECKPOINT, RESULT, write_json
from prepare_projection_training import (
    BANK as PRIOR_BANK,
    CHECKPOINT as PRIOR_CHECKPOINT,
)
from train_projection_encoder import (
    Bank,
    MASKS,
    ProjectionEncoder,
    evaluate,
    forward,
    gather,
    init,
    patient_scores,
)
from ingest_ct_device import sha
from prepare_projection_dose_test import BANK as REDUCED_BANK

SEED = 74013
STEPS = 1152
CHECK_EVERY = 288
BATCH = 32
PARENT = PRIOR_CHECKPOINT / "encoder.pt"


def score(model, bank, rank, world):
    return patient_scores(gather(evaluate(model, bank, rank, world, BATCH), world))


def batches(size, total):
    rng = np.random.default_rng(SEED)
    remainder = np.empty(0, dtype=np.int64)
    while True:
        samples = np.concatenate((remainder, rng.permutation(size)))
        stop = len(samples) // total * total
        yield from samples[:stop].reshape(-1, total)
        remainder = samples[stop:]


def fit(arm, rank, world):
    bank_path = PRIOR_BANK if arm == "control" else BANK
    train = Bank("train", rank, bank_path, region="chest" if arm == "dense" else None)
    validation = Bank("validation", rank, PRIOR_BANK)
    if set(train.patients) & set(validation.patients):
        raise ValueError("Patient overlap between fitting and validation")
    source = torch.load(PARENT, map_location="cpu", weights_only=True)
    model = ProjectionEncoder().to(rank)
    model.load_state_dict(source["state"])
    net = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    opt = torch.optim.AdamW(net.parameters(), lr=8e-5, weight_decay=0.01, fused=True)
    rng = torch.Generator(device=train.data.device).manual_seed(SEED + rank)
    samples = batches(len(train.data), BATCH * world)
    history = []
    best = math.inf
    for step in range(STEPS + 1):
        if step:
            net.train()
            opt.param_groups[0]["lr"] = (
                8e-5
                * min(step / 48, 1)
                * (0.1 + 0.9 * (1 + math.cos(math.pi * step / STEPS)) / 2)
            )
            opt.zero_grad(set_to_none=True)
            loss, _ = forward(
                net,
                train,
                next(samples)[rank::world],
                rng,
                MASKS[(step - 1) % len(MASKS)],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        if step % CHECK_EVERY:
            continue
        metrics = score(model, validation, rank, world).mean().to_dict()
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Invalid validation result")
        if rank == 0:
            history.append(dict(step=step, **metrics))
            print(arm, history[-1], flush=True)
            write_json(RESULT / f"{arm}_validation.json", history)
            if metrics["learned"] < best:
                best = metrics["learned"]
                out = CHECKPOINT / (arm + ".pt")
                tmp = out.with_suffix(".part")
                torch.save(
                    dict(
                        state=model.state_dict(),
                        step=step,
                        validation_rmse=best,
                        parent_sha256=sha(PARENT),
                        manifest_sha256=sha(bank_path / "manifest.json"),
                    ),
                    tmp,
                )
                tmp.replace(out)


def interval(values, groups):
    rng = np.random.default_rng(74014)
    draws = [
        rng.choice(values[groups == v], (10000, (groups == v).sum()), replace=True)
        for v in np.unique(groups)
    ]
    return np.quantile(
        np.concatenate(draws, axis=1).mean(axis=1), [0.025, 0.975]
    ).tolist()


def test(rank, world, with_dense=False):
    paths = {
        "parent": PARENT,
        "control": CHECKPOINT / "control.pt",
        "expanded": CHECKPOINT / "expanded.pt",
    }
    if with_dense:
        paths["dense"] = CHECKPOINT / "dense.pt"
    prefix = "four_arm_" if with_dense else ""
    model = ProjectionEncoder().to(rank)
    report = {}
    for split in ("test", "transfer", "reduced_dose"):
        bank = Bank(split, rank, REDUCED_BANK if split == "reduced_dose" else BANK)
        results = {}
        for arm, path in paths.items():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if arm != "parent" and state["parent_sha256"] != sha(PARENT):
                raise ValueError("Continuation parent mismatch")
            if arm != "parent" and state["manifest_sha256"] != sha(
                (PRIOR_BANK if arm == "control" else BANK) / "manifest.json"
            ):
                raise ValueError("Continuation training source mismatch")
            model.load_state_dict(state["state"])
            results[arm] = score(model, bank, rank, world)
        if rank == 0:
            frame = results["parent"][
                ["vertical", "horizontal", "distance_weighted"]
            ].copy()
            for arm, scores in results.items():
                frame[arm] = scores["learned"]
                frame[arm + "_axis_deg"] = scores["angle_mae_deg"]
            frame.to_csv(RESULT / f"{prefix}{split}_patients.csv")
            deltas = {}
            for ref in ["parent", "control", "distance_weighted"] + (
                ["dense"] if with_dense else []
            ):
                d = (frame["expanded"] - frame[ref]).to_numpy()
                deltas[ref] = {
                    "rmse_change": float(d.mean()),
                    "paired_patient_95pct": interval(
                        d, frame.index.get_level_values("vendor").to_numpy()
                    ),
                }
            if with_dense:
                d = (frame["dense"] - frame["control"]).to_numpy()
                density_effect = {
                    "rmse_change": float(d.mean()),
                    "paired_patient_95pct": interval(
                        d, frame.index.get_level_values("vendor").to_numpy()
                    ),
                }
            report[split] = {
                **({"dense_minus_control": density_effect} if with_dense else {}),
                "patients": len(frame),
                "views": len(bank.data),
                "mean": frame.mean().to_dict(),
                "by_vendor": frame.groupby(level="vendor").mean().to_dict("index"),
                "expanded_minus": deltas,
            }
            print(split, report[split]["mean"], flush=True)
    if rank == 0:
        write_json(
            RESULT / (prefix + "evaluation.json"),
            {"weights": {k: sha(p) for k, p in paths.items()}, "results": report},
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("control", "expanded", "dense", "test"))
    ap.add_argument(
        "--with-dense",
        action="store_true",
        help="Include the chest-density comparison during evaluation",
    )
    args = ap.parse_args()
    stage = args.stage
    rank, world = init()
    if world != 4:
        raise ValueError(
            "This comparison requires four ranks for identical evaluation masks"
        )
    RESULT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    try:
        if stage == "test":
            test(rank, world, args.with_dense)
        else:
            fit(stage, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
