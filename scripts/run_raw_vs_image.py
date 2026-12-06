"""Run every arm, target, fold and seed of the raw-versus-image study across GPUs."""

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", nargs="+", default=["nodule", "sex"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--per-gpu", type=int, default=3)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--train-dose", default="full")
    a = p.parse_args()
    jobs = list(itertools.product(a.seeds, a.targets, range(5), ["projection", "image"]))
    slots = {(g, i): None for g in a.gpus for i in range(a.per_gpu)}
    log = ROOT / f"logs/raw_vs_image_{a.train_dose}"
    log.mkdir(parents=True, exist_ok=True)
    failed = 0
    while jobs or any(slots.values()):
        for slot, proc in slots.items():
            if proc is not None and proc.poll() is not None:
                failed += proc.returncode != 0
                print(time.strftime("%H:%M:%S"), "exit", proc.returncode, *proc.args[3:11], flush=True)
                slots[slot] = proc = None
            if proc is None and jobs:
                seed, target, fold, arm = jobs.pop(0)
                cmd = [sys.executable, "-W", "ignore", str(ROOT / "scripts/train_raw_vs_image.py"), "--arm", arm,
                       "--target", target, "--fold", str(fold), "--seed", str(seed), "--steps", str(a.steps),
                       "--device", f"cuda:{slot[0]}", "--train-dose", a.train_dose]  # fmt: skip
                with (log / f"{target}_{arm}_seed{seed}_fold{fold}.log").open("a") as f:
                    slots[slot] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        time.sleep(5)
    print("finished; failed runs:", failed, flush=True)
