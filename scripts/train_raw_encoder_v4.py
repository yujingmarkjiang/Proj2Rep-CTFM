'Detector-measurement encoder, version 4: reconstruction network and encoder trained together.'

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
import raw_backproject as bp  # noqa: E402
import train_raw_encoder as v1  # noqa: E402
import train_raw_to_image as r2i  # noqa: E402
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
DIM, GRID, IMAGE_SHAPE = v1.DIM, v1.GRID, v1.IMAGE_SHAPE


class Slabs(Dataset):
    """Rows of (patient, z0, mirror, noise): back-projected slab, scanner slab, scanner field-of-view mask."""

    def __init__(self, table):
        self.table, self.cache = table.reset_index(drop=True), {}

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        r = self.table.iloc[i]
        if r.patient not in self.cache:
            z = np.array(json.loads((bp.OUT / r.patient / "meta.json").read_text())["z_mm"])
            self.cache[r.patient] = (r2i.Volumes(r.patient, "raw"), z)
        v, z = self.cache[r.patient]
        keep = np.flatnonzero(np.abs(z - r.z0) <= base.HALF)
        x, y, m = v.take(keep[0], keep[-1] + 1, float(r.noise))
        if z[keep[0]] > z[keep[-1]]:
            x, y, m = x.flip(0), y.flip(0), m.flip(0)
        if r.mirror:
            x, y, m = x.flip(2), y.flip(2), m.flip(2)
        return x[None], y[None], m[None], i


def field_of_view(x, y, m, rng, zoom=(0.8, 1.2), move=0.2):
    """One random in-plane zoom and shift for a batch of one; half the time nothing. Outside is air."""
    if torch.rand(1, generator=rng).item() < 0.5:
        return x, y, m
    s = torch.empty(1).uniform_(*zoom, generator=rng).item()
    dx, dy = ((torch.rand(2, generator=rng) - 0.5) * move).tolist()
    theta = torch.tensor([[[s, 0, 0, dx], [0, s, 0, dy], [0, 0, 1, 0]]], device=x.device)
    g = F.affine_grid(theta, x.shape, align_corners=False)
    warp = lambda v: F.grid_sample(v + 1.024, g, padding_mode="zeros", align_corners=False) - 1.024  # noqa: E731
    return warp(x), warp(y), F.grid_sample(m.float(), g, padding_mode="zeros", align_corners=False) > 0.5


def as_encoder_input(v):
    """Thousands of HU, (B, 1, slices, 512, 512) -> the image encoder's 24 x 256 x 256 input."""
    u = ((v * 1000).clamp(-1024, 2048) + 1024) / 3072
    return F.interpolate(u, IMAGE_SHAPE, mode="trilinear", align_corners=False)


def pooled(h):
    return h.mean((2, 3, 4)), F.adaptive_avg_pool3d(h, (1, GRID, GRID)).flatten(2).transpose(1, 2)


class RawEncoder(nn.Module):
    def __init__(self, device):
        super().__init__()
        from ct_pilot import load_model

        self.restorer = r2i.Restorer()
        self.encoder = load_model(device)

    def forward(self, x, m):
        """Returns the intermediate image (thousands of HU) and the encoder's feature maps."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            image = self.restorer(x).float()
            image = torch.where(m, image, torch.full_like(image, -1.024))
            return image, [h.float() for h in self.encoder(as_encoder_input(image))]


def draw(scans, frame, n, rng, max_noise=1.3):
    rows = []
    for _ in range(n):
        p = frame.patient.iloc[rng.integers(len(frame))]
        noise = 0.0 if rng.random() < 0.2 else rng.uniform(0, max_noise)
        rows.append({"patient": p, "z0": rng.uniform(scans[p].lo, scans[p].hi), "mirror": int(rng.integers(2)), "noise": noise})
    return pd.DataFrame(rows)


def run(a):
    out, ckpt = ROOT / "results" / a.name, ROOT / "checkpoints" / a.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    name = f"fold{a.fold}" if a.fold >= 0 else "all"
    frame, _ = base.patients()
    train, test = frame[frame.fold != a.fold], frame[frame.fold == a.fold]
    from ct_pilot import load_model

    dev = a.device
    teacher = load_model(dev).requires_grad_(False).eval()

    def teach(y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return [h.float() for h in teacher(as_encoder_input(y))]

    model = RawEncoder(dev).to(dev)
    weights = ckpt / f"{name}.pt"
    if weights.exists():
        model.load_state_dict(torch.load(weights, map_location=dev, weights_only=True))
    else:
        torch.manual_seed(abs(a.fold))
        rng, gen = np.random.default_rng(abs(a.fold)), torch.Generator().manual_seed(abs(a.fold))
        if a.init:
            model.restorer.load_state_dict(torch.load(ROOT / "checkpoints" / a.init / f"{name}.pt", map_location=dev, weights_only=True))
        scans = {p: base.Scan(p, "image", "full") for p in train.patient}
        s, r = [], []
        with torch.inference_mode():
            for _, y, _, _ in DataLoader(Slabs(draw(scans, train, a.stats, rng).assign(noise=0.0)), 1, num_workers=a.workers):
                u, w = pooled(teach(y.to(dev))[-1])
                s.append(u)
                r.append(w.flatten(0, 1))
        s, r = torch.cat(s), torch.cat(r)
        sm, ss, rm, rs = s.mean(0), s.std(0).clamp_min(1e-4), r.mean(0), r.std(0).clamp_min(1e-4)

        loader = DataLoader(Slabs(draw(scans, train, a.steps * a.batch, rng)), 1, num_workers=a.workers, prefetch_factor=4)
        opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
        start, hist, curve = time.time(), [], []
        model.train()
        opt.zero_grad(set_to_none=True)
        for k, (x, y, m, _) in enumerate(loader):
            x, y, m = field_of_view(x.to(dev), y.to(dev), m.to(dev), gen)
            with torch.no_grad():
                target = teach(y)
                ts, tr = pooled(target[-1])
            image, got = model(x, m)
            ps, pr = pooled(got[-1])
            pixel = ((image - y).abs() * m).sum() / m.sum().clamp_min(1)
            levels = sum(F.mse_loss(g, t) / t.var() for g, t in zip(got, target, strict=True)) / len(target)
            ls, lr = F.mse_loss((ps - sm) / ss, (ts - sm) / ss), F.mse_loss((pr - rm) / rs, (tr - rm) / rs)
            ((ls + lr + levels + a.pixel * pixel) / a.batch).backward()
            hist.append((ls.item(), lr.item(), levels.item(), pixel.item()))
            if k % a.batch == a.batch - 1:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step = k // a.batch + 1
                if step % 100 == 0:
                    h = np.mean(hist[-100 * a.batch :], 0)
                    curve.append([step, *map(float, h)])
                    print(a.name, name, step, "slab", round(float(h[0]), 4), "regions", round(float(h[1]), 4), "levels", round(float(h[2]), 4),
                          "mae HU", round(1000 * float(h[3]), 1), round(time.time() - start), flush=True)  # fmt: skip
        torch.save(model.state_dict(), weights)
        (out / f"{name}.json").write_text(json.dumps({
            "steps": a.steps, "batch": a.batch, "lr": a.lr, "pixel": a.pixel, "init": a.init, "seconds": time.time() - start,
            "curve": curve, "train_patients": len(train), "parameters": sum(p.numel() for p in model.parameters())}, indent=2) + "\n")  # fmt: skip

    if not len(test):
        return
    model.eval()
    scans = {p: base.Scan(p, "image", "full") for p in test.patient}
    low = {p: base.Scan(p, "image", "low") for p in test.patient if (base.FULL / p / "low_dose_images.json").exists()}
    t = v1.grid(scans, test)
    n = len(t)
    res = {"patient": t.patient.to_numpy().astype(str), "z0": t.z0.to_numpy(),
           "fraction": np.concatenate([np.linspace(0, 1, k) for k in t.groupby("patient", sort=False).size()])}  # fmt: skip
    for k in ("image_full", "image_low", "raw_full", "raw_low"):
        res[k] = np.full((n, DIM), np.nan, np.float32)
        res[f"{k}_regions"] = np.full((n, GRID * GRID, DIM), np.nan, np.float16)

    def put(key, i, h):
        s, r = pooled(h)
        res[key][i] = s.cpu().numpy()
        res[f"{key}_regions"][i] = r.cpu().numpy()

    with torch.inference_mode():
        for dose, noise in (("full", 0.0), ("low", 1.0)):
            for x, y, m, i in DataLoader(Slabs(t.assign(noise=noise)), 1, num_workers=a.workers):
                put(f"raw_{dose}", i.numpy(), model(x.to(dev), m.to(dev))[1][-1])
                if dose == "full":
                    put("image_full", i.numpy(), teach(y.to(dev))[-1])
        tl = t[t.patient.isin(low)]
        for image, i in DataLoader(v1.ImagesOnly(low, tl), 16, num_workers=a.workers):
            s, r = v1.teach(teacher, image.to(dev))
            j = tl.index.to_numpy()[i.numpy()]
            res["image_low"][j], res["image_low_regions"][j] = s.cpu().numpy(), r.cpu().numpy()
    e = res["raw_full"] - res["image_full"]
    print("held-out slabs", n, "rmse", float(np.sqrt(np.nanmean(e**2))), "target sd", float(res["image_full"].std(0).mean()), flush=True)
    np.savez_compressed(out / f"{name}.npz", **res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--name", default="raw_encoder_v4")
    p.add_argument("--init", default="raw_to_image_v2", help="raw-to-image checkpoints to start the reconstruction network from ('' for none)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=2, help="slabs per optimiser step (gradient accumulation)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--pixel", type=float, default=2.0)
    p.add_argument("--stats", type=int, default=300)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
