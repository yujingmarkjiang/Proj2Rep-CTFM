"""Freeze the expanded first-cycle fitting context and replay both later cycles."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from copd_curve_model import CKPT as OLD_CKPT, RESULT as OLD_RESULT, digest
from evaluate_copd_baselines import metric_set
from prepare_copd_curves import cpu_budget
from spiro_transfer_model import FULL, HEAD_WEIGHTS, KINDS, frame, head, load_context
from train_spiro_encoder import CHECKPOINT, RESULT


def lock():
    train = frame("train")
    participants = pd.read_csv(RESULT / "patients.csv")
    if set(train.index.str.rsplit("_", n=1).str[-1].astype(int)) & set(
        participants.loc[participants.source == "E", "seqn"]
    ):
        raise ValueError("Supervised participants overlap pretraining")
    if (
        not train.index.is_unique
        or not train.index.str.startswith("NHANES_2007_2008_").all()
    ):
        raise ValueError("Training identity mismatch")
    path = CHECKPOINT / "obstruction_context.csv"
    train[FULL + ["post_ratio"]].to_csv(path, index_label="patient_id")
    cfg = {
        "context_sha256": digest(path),
        "encoder_sha256": digest(CHECKPOINT / "encoder.pt"),
        "v1_sha256": digest(OLD_CKPT / "selection.json"),
        "head_order": KINDS,
        "head_weights": HEAD_WEIGHTS.tolist(),
        "old_model_weight": 0.5,
        "training_patients": len(train),
        "training_age_18_39": int((train.age_years < 40).sum()),
        "primary_metric": "paired Brier score on all original test patients",
        "primary_model": "half prior v1 curve ensemble and half expanded embedding ensemble",
        "selection": "fixed component weights before validation and temporal test replay",
        "head_code_sha256": digest(Path(__file__).with_name("spiro_transfer_model.py")),
    }
    (CHECKPOINT / "obstruction.json").write_text(json.dumps(cfg, indent=2) + "\n")


def worker(arm, kind, gpu, threads, train, query):
    import torch

    torch.set_num_threads(threads)
    if gpu.startswith("cuda"):
        torch.cuda.set_device(gpu)
    with threadpool_limits(limits=threads):
        p = head(train, query, kind, arm == "learned", gpu, threads)
    return f"{arm}_{kind}", p


def assess():
    import torch

    train, spec = load_context()
    if spec["v1_sha256"] != digest(OLD_CKPT / "selection.json"):
        raise ValueError("Historical v1 changed")
    qs = [frame(s).drop(columns="post_ratio") for s in ("validation", "test")]
    query = pd.concat(qs)
    if not query.index.is_unique or len(query.index.intersection(train.index)):
        raise ValueError("Overlapping participants")
    
    k = min(4, torch.cuda.device_count())
    threads = max(1, (cpu_budget() - 2) // max(k, 1))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(k, 1), mp_context=ctx) as pool:
        for s, q in zip(("validation", "test"), qs, strict=True):
            out = pd.DataFrame(index=q.index)
            tasks = [
                (arm, kind) for arm in ("learned", "ablated") for kind in KINDS[:2]
            ]
            for i in range(0, len(tasks), max(k, 1)):
                jobs = [
                    pool.submit(
                        worker,
                        arm,
                        kind,
                        f"cuda:{j}" if k else "cpu",
                        threads,
                        train,
                        q,
                    )
                    for j, (arm, kind) in enumerate(tasks[i : i + max(1, k)])
                ]
                for job in jobs:
                    name, p = job.result()
                    out[name] = p
            with threadpool_limits(limits=2):
                for arm in ("learned", "ablated"):
                    out[f"{arm}_ridge"] = head(
                        train, q, "ridge", arm == "learned", "cpu", 1
                    )
                    out[arm] = (
                        out[[f"{arm}_{kind}" for kind in KINDS]].to_numpy()
                        @ spec["head_weights"]
                    )
            old = pd.read_csv(
                OLD_RESULT / f"{s}_predictions.csv", index_col="patient_id"
            ).loc[q.index]
            out["v1"] = old.ensemble
            out["combined"] = 0.5 * (out.v1 + out.learned)
            out["combined_no_embedding"] = 0.5 * (out.v1 + out.ablated)
            y = (frame(s).post_ratio < 0.70).to_numpy(dtype=int)
            if not np.array_equal(old.label, y) or not np.isfinite(out).all(axis=None):
                raise ValueError("Label or prediction mismatch")
            met = {name: metric_set(y, p >= 0.5, p) for name, p in out.items()}
            idx = np.random.default_rng(4197).integers(len(y), size=(10000, len(y)))
            diffs = {}
            for model, ref in [
                ("combined", "v1"),
                ("learned", "ablated"),
                ("combined", "combined_no_embedding"),
            ]:
                d = (out[model].to_numpy() - y) ** 2 - (out[ref].to_numpy() - y) ** 2
                diffs[f"{model}_minus_{ref}"] = {
                    "difference": float(d.mean()),
                    "ci95": np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
                }
            out.assign(label=y).to_csv(
                RESULT / f"obstruction_{s}.csv", index_label="patient_id"
            )
            (RESULT / f"obstruction_{s}.json").write_text(
                json.dumps(
                    {
                        "n": len(q),
                        "metrics": met,
                        "paired": diffs,
                        "lock_sha256": digest(CHECKPOINT / "obstruction.json"),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                s,
                len(q),
                met["combined"]["brier"],
                met["combined"]["auroc"],
                diffs,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "evaluate"])
    (lock if parser.parse_args().stage == "lock" else assess)()
