'Train a detector-measurement encoder to reproduce a frozen image encoder.'

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
OUT = ROOT / "results/raw_encoder_v1"
CKPT = ROOT / "checkpoints/raw_encoder_v1"
IMAGE_SHAPE = (24, 256, 256)
GRID = 4  
DIM = 512


def teacher_slab(scan, z0, mirror=False):
    """Reconstructed slices of the slab in the teacher's input convention (S, P, L)."""
    keep = np.flatnonzero(np.abs(scan.z - z0) <= base.HALF)
    x = torch.from_numpy(np.ascontiguousarray(scan.x[keep[0] : keep[-1] + 1])).float()
    if scan.z[keep[0]] > scan.z[keep[-1]]:
        x = x.flip(0)
    x = (x.clamp(-1024, 2048) + 1024) / 3072
    if mirror:
        x = x.flip(2)
    return F.interpolate(x[None, None], IMAGE_SHAPE, mode="trilinear", align_corners=False)[0]


class Pairs(Dataset):
    """Rows of (patient, z0, mirror, dose): measurements and the matching image slab."""

    def __init__(self, images, projections, table, image_dose="full"):
        self.images, self.projections, self.table = images, projections, table.reset_index(drop=True)
        self.image_dose = image_dose

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        r = self.table.iloc[i]
        x = self.projections[r.dose][r.patient].slab("projection", r.z0, bool(r.mirror))
        return x, teacher_slab(self.images[self.image_dose][r.patient], r.z0, bool(r.mirror)), i


class ImagesOnly(Dataset):
    def __init__(self, scans, table):
        self.scans, self.table = scans, table.reset_index(drop=True)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        r = self.table.iloc[i]
        return teacher_slab(self.scans[r.patient], r.z0, bool(r.mirror)), i


@torch.no_grad()
def teach(teacher, image):
    """Slab embedding (B, 512) and regional embeddings (B, 16, 512)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = teacher(image)[-1].float()
    return h.mean((2, 3, 4)), F.adaptive_avg_pool3d(h, (1, GRID, GRID)).flatten(2).transpose(1, 2)


class RawEncoder(nn.Module):
    """Detector measurements -> embeddings in the image encoder's feature space."""

    def __init__(self):
        super().__init__()
        self.body = base.Net(base.STRIDES["projection"]).body
        self.neck = nn.Sequential(nn.Linear(768, 2048), nn.GELU())
        self.slab = nn.Linear(2048, DIM)
        self.regions = nn.Linear(2048, GRID * GRID * DIM)
        for name in ("slab_mean", "slab_std", "region_mean", "region_std"):
            self.register_buffer(name, torch.zeros(DIM) if name.endswith("mean") else torch.ones(DIM))

    def standardized(self, x):
        h = self.body(x)
        h = self.neck(torch.cat([h.amax((2, 3, 4)), h.mean((2, 3, 4))], 1))
        return self.slab(h), self.regions(h).view(-1, GRID * GRID, DIM)

    def forward(self, x):
        """Embeddings in teacher units: slab (B, 512) and regions (B, 16, 512)."""
        s, r = self.standardized(x)
        return s.float() * self.slab_std + self.slab_mean, r.float() * self.region_std + self.region_mean


def draw(scans, frame, n, rng):
    rows = []
    for _ in range(n):
        p = frame.patient.iloc[rng.integers(len(frame))]
        rows.append({"patient": p, "z0": rng.uniform(scans[p].lo, scans[p].hi), "mirror": int(rng.integers(2)),
                     "dose": ("full", "low")[rng.integers(2)]})  # fmt: skip
    return pd.DataFrame(rows)


def grid(scans, frame):
    rows = [{"patient": p, "z0": z0, "mirror": 0}
            for p in frame.patient for z0 in np.arange(scans[p].lo, scans[p].hi + 1e-6, base.STEP)]  # fmt: skip
    return pd.DataFrame(rows)


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    name = f"fold{a.fold}"
    frame, _ = base.patients()
    train, test = frame[frame.fold != a.fold], frame[frame.fold == a.fold]
    if a.limit:
        train, test = train.head(a.limit), test.head(max(2, a.limit // 4))
    from ct_pilot import load_model

    teacher = load_model(a.device).requires_grad_(False).eval()
    model = RawEncoder().to(a.device).to(memory_format=torch.channels_last_3d)
    weights = CKPT / f"{name}.pt"
    log = {}
    if weights.exists() and not a.limit:
        model.load_state_dict(torch.load(weights, map_location=a.device, weights_only=True))
    else:
        torch.manual_seed(a.fold)
        rng = np.random.default_rng(a.fold)
        images = {"full": {p: base.Scan(p, "image", "full") for p in train.patient}}
        projections = {d: {p: base.Scan(p, "projection", d) for p in train.patient} for d in ("full", "low")}
        
        t = draw(images["full"], train, a.stats, rng)
        s, r = [], []
        for image, _ in DataLoader(ImagesOnly(images["full"], t), 16, num_workers=a.workers):
            u, v = teach(teacher, image.to(a.device))
            s.append(u)
            r.append(v.flatten(0, 1))
        s, r = torch.cat(s), torch.cat(r)
        model.slab_mean.copy_(s.mean(0))
        model.slab_std.copy_(s.std(0).clamp_min(1e-4))
        model.region_mean.copy_(r.mean(0))
        model.region_std.copy_(r.std(0).clamp_min(1e-4))

        table = draw(images["full"], train, a.steps * a.batch, rng)
        loader = DataLoader(Pairs(images, projections, table), a.batch, num_workers=a.workers, drop_last=True,
                            persistent_workers=True, prefetch_factor=4)  # fmt: skip
        opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
        start, losses, curve, first = time.time(), [], [], 0
        partial = CKPT / f"{name}.partial.pt"
        if partial.exists() and not a.limit:  
            state = torch.load(partial, map_location=a.device, weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            first, curve, start = state["step"], state["curve"], time.time() - state["seconds"]
            loader = DataLoader(Pairs(images, projections, table.iloc[first * a.batch :]), a.batch, num_workers=a.workers,
                                drop_last=True, persistent_workers=True, prefetch_factor=4)  # fmt: skip
            print(name, "resumed at step", first, flush=True)
        model.train()
        for step, (x, image, _) in enumerate(loader, first):
            ts, tr = teach(teacher, image.to(a.device, non_blocking=True))
            ts, tr = (ts - model.slab_mean) / model.slab_std, (tr - model.region_mean) / model.region_std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ps, pr = model.standardized(x.to(a.device, non_blocking=True))
            ls, lr = F.mse_loss(ps.float(), ts), F.mse_loss(pr.float(), tr)
            loss = ls + lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append((ls.item(), lr.item()))
            if step % 100 == 99:
                m = np.mean(losses[-100:], 0)
                curve.append([step + 1, float(m[0]), float(m[1])])
                print(name, step + 1, round(float(m[0]), 4), round(float(m[1]), 4), round(time.time() - start), flush=True)
            if step % 500 == 499 and not a.limit:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1,
                            "curve": curve, "seconds": time.time() - start}, partial.with_suffix(".tmp"))  # fmt: skip
                partial.with_suffix(".tmp").replace(partial)
        log = {"steps": a.steps, "batch": a.batch, "lr": a.lr, "seconds": time.time() - start, "curve": curve,
               "train_patients": len(train), "parameters": sum(p.numel() for p in model.parameters())}  # fmt: skip
        if not a.limit:
            torch.save(model.state_dict(), weights)
            (OUT / f"{name}.json").write_text(json.dumps(log, indent=2) + "\n")
            partial.unlink(missing_ok=True)

    
    model.eval()
    images = {"full": {p: base.Scan(p, "image", "full") for p in test.patient}}
    low = [p for p in test.patient if (base.FULL / p / "low_dose_images.json").exists()]
    images["low"] = {p: base.Scan(p, "image", "low") for p in low}
    projections = {d: {p: base.Scan(p, "projection", d) for p in test.patient} for d in ("full", "low")}
    t = grid(images["full"], test)
    n = len(t)
    out = {"patient": t.patient.to_numpy().astype(str), "z0": t.z0.to_numpy(),
           "fraction": np.concatenate([np.linspace(0, 1, k) for k in t.groupby("patient", sort=False).size()])}  # fmt: skip
    for dose in ("full", "low"):
        out[f"image_{dose}"] = np.full((n, DIM), np.nan, np.float32)
        out[f"raw_{dose}"] = np.zeros((n, DIM), np.float32)
        out[f"image_{dose}_regions"] = np.full((n, GRID * GRID, DIM), np.nan, np.float16)
        out[f"raw_{dose}_regions"] = np.zeros((n, GRID * GRID, DIM), np.float16)
        td = t.assign(dose=dose)
        for x, image, i in DataLoader(Pairs(images, projections, td), 16, num_workers=a.workers):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                s, r = model(x.to(a.device))
            out[f"raw_{dose}"][i.numpy()] = s.float().cpu().numpy()
            out[f"raw_{dose}_regions"][i.numpy()] = r.float().cpu().numpy()
            if dose == "full":
                s, r = teach(teacher, image.to(a.device))
                out["image_full"][i.numpy()] = s.cpu().numpy()
                out["image_full_regions"][i.numpy()] = r.cpu().numpy()
    if low:
        tl = t[t.patient.isin(low)]
        for image, i in DataLoader(ImagesOnly(images["low"], tl), 16, num_workers=a.workers):
            s, r = teach(teacher, image.to(a.device))
            out["image_low"][tl.index[i.numpy()]] = s.cpu().numpy()
            out["image_low_regions"][tl.index[i.numpy()]] = r.cpu().numpy()
    if a.limit:
        e = out["raw_full"] - out["image_full"]
        print("smoke: held-out slabs", n, "rmse", float(np.sqrt((e**2).mean())), "target sd", float(out["image_full"].std(0).mean()))
        return
    np.savez_compressed(OUT / f"{name}.npz", **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--stats", type=int, default=800)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0, help="smoke test on this many training patients; writes nothing")
    run(p.parse_args())
