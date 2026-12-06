"Recompute an encoder's BatchNorm running statistics on clean (routine-dose, all-view) training slabs."

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_encoder as v1  # noqa: E402
import train_raw_encoder_v2 as v2  # noqa: E402
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bank", default="dn3_")
    p.add_argument("--batches", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    name = f"fold{a.fold}" if a.fold >= 0 else "all"
    state = torch.load(ROOT / "checkpoints" / a.model / f"{name}.pt", map_location=a.device, weights_only=True)
    cond = any(k.startswith("film.") for k in state)
    enc = v2.Encoder(a.device, cond=cond).to(memory_format=torch.channels_last_3d)
    enc.load_state_dict(state)
    frame = pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True)
    train = frame[frame.fold != a.fold]
    images = {q: base.Scan(q, "image", "full") for q in train.patient}
    student = {q: v2.Bank(q, f"{a.bank}{a.fold}", False) for q in train.patient}  
    rng = np.random.default_rng(1234)
    table = v2.draw(images, train, a.batches * a.batch, rng, 0.0, fixed=0.0)
    bns = [m for m in enc.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  
    enc.eval()
    for m in bns:
        m.train()
    with torch.no_grad():
        for x, _, _, c in DataLoader(v2.Pairs(images, student, table), a.batch, num_workers=a.workers):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc(x.to(a.device), c.to(a.device))
    enc.eval()
    out = ROOT / "checkpoints" / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.save(enc.state_dict(), out / f"{name}.pt")
    print("recalibrated", len(bns), "BatchNorm layers on", len(table), "clean slabs ->", out / f"{name}.pt", flush=True)
    if a.fold >= 0:  
        cmd = [sys.executable, str(ROOT / "scripts/train_raw_encoder_v2.py"), "--fold", str(a.fold), "--name", a.out, "--body", "CL",
               "--bank", a.bank, "--device", a.device] + (["--cond"] if cond else [])  # fmt: skip
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
