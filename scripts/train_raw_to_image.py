'Raw-to-image network: detector measurements to a scanner-like image.'

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_backproject as bp  # noqa: E402
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
DEPTH, CROP = 8, 256


def scale(x, lo=-1024, hi=3000):
    return x.float().clamp(lo, hi) / 1000


class Volumes:
    """One patient's network input (both doses) and the scanner image on the same slices."""

    def __init__(self, patient, source):
        m = json.loads((bp.OUT / patient / "meta.json").read_text())
        self.slices = np.array(m["slices"])
        self.image = np.load(bp.FULL / patient / "full_dose_images.npy", mmap_mode="r")
        if source == "image":
            self.full = self.image
            self.low = np.load(bp.FULL / patient / "low_dose_images.npy", mmap_mode="r")
            self.index = self.slices
        else:
            self.full = np.load(bp.FINE / patient / "full_dose.npy", mmap_mode="r")
            self.low = np.load(bp.FINE / patient / "low_dose.npy", mmap_mode="r")
            self.index = np.arange(len(self.slices))

    def __len__(self):
        return len(self.slices)

    def take(self, a, b, noise, ys=slice(None), xs=slice(None)):
        """Slices a..b of the input at the given noise multiple, the target, and where the target is defined."""
        i = self.index[a:b]
        x = torch.from_numpy(np.ascontiguousarray(self.full[i[0] : i[-1] + 1, ys, xs])).float()
        if noise:
            x = x + noise * (torch.from_numpy(np.ascontiguousarray(self.low[i[0] : i[-1] + 1, ys, xs])).float() - x)
        j = self.slices[a:b]
        y = torch.from_numpy(np.ascontiguousarray(self.image[j[0] : j[-1] + 1, ys, xs])).float()
        return scale(x, -2000, 4000), scale(y), y > -1500  


class Crops(Dataset):
    def __init__(self, patients, source, n, seed, fixed=None, depth=DEPTH, crop=CROP):
        self.patients, self.source, self.n, self.seed, self.fixed = list(patients), source, n, seed, fixed
        self.depth, self.crop, self.cache = depth, crop, {}

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        p = self.patients[rng.integers(len(self.patients))]
        if p not in self.cache:
            self.cache[p] = Volumes(p, self.source)
        v = self.cache[p]
        a = rng.integers(0, len(v) - self.depth + 1)
        r, c = rng.integers(0, 512 - self.crop + 1, 2)
        noise = self.fixed if self.fixed is not None else 0.0 if rng.random() < 0.2 else rng.uniform(0, 1.3)
        x, y, m = v.take(a, a + self.depth, noise, slice(r, r + self.crop), slice(c, c + self.crop))
        for d in (0, 2):
            if rng.random() < 0.5:
                x, y, m = x.flip(d), y.flip(d), m.flip(d)
        return x[None], y[None], m[None]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv3d(c, c, 3, padding=1), nn.Conv3d(c, c, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(F.silu(self.n2(self.a(F.silu(self.n1(x))))))


class Restorer(nn.Module):
    """Three-level residual U-Net; only the in-plane axes are downsampled."""

    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Conv3d(1, c, 3, padding=1)
        self.e1 = nn.Sequential(Block(c), Block(c))
        self.d1 = nn.Conv3d(c, 2 * c, (1, 2, 2), stride=(1, 2, 2))
        self.e2 = nn.Sequential(Block(2 * c), Block(2 * c))
        self.d2 = nn.Conv3d(2 * c, 4 * c, (1, 2, 2), stride=(1, 2, 2))
        self.mid = nn.Sequential(*[Block(4 * c) for _ in range(4)])
        self.u2 = nn.ConvTranspose3d(4 * c, 2 * c, (1, 2, 2), stride=(1, 2, 2))
        self.g2 = nn.Sequential(Block(2 * c), Block(2 * c))
        self.u1 = nn.ConvTranspose3d(2 * c, c, (1, 2, 2), stride=(1, 2, 2))
        self.g1 = nn.Sequential(Block(c), Block(c))
        self.head = nn.Conv3d(c, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        """x: (B, 1, slices, H, W) in thousands of HU; H and W multiples of 4."""
        a = self.e1(self.stem(x))
        b = self.e2(self.d1(a))
        h = self.mid(self.d2(b))
        h = self.g2(b + self.u2(h))
        h = self.g1(a + self.u1(h))
        return x + self.head(h)


def ctfm_features(teacher, v):
    """v: (B, 1, slices, H, W) in thousands of HU -> the image encoder's feature maps at its input scale."""
    u = ((v * 1000).clamp(-1024, 2048) + 1024) / 3072
    u = F.interpolate(u, (v.shape[2], v.shape[3] // 2, v.shape[4] // 2), mode="trilinear", align_corners=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return [h.float() for h in teacher(u)]


def split(a):
    frame, _ = base.patients()
    has_low = lambda p: (bp.FULL / p / "low_dose_images.json").exists()  # noqa: E731
    train, test = frame[frame.fold != a.fold], frame[frame.fold == a.fold] if a.fold >= 0 else frame
    if a.source == "image":
        train, test = train[train.patient.map(has_low)], test[test.patient.map(has_low)]
    return train.patient.tolist(), test.patient.tolist()


def train(a):
    ckpt, out = ROOT / "checkpoints" / a.name, ROOT / "results" / a.name
    ckpt.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tr, _ = split(a)
    name = f"fold{a.fold}" if a.fold >= 0 else "all"
    torch.manual_seed(abs(a.fold))
    model = Restorer().to(a.device).to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    teacher = None
    if a.feature:
        from ct_pilot import load_model

        teacher = load_model(a.device).requires_grad_(False).eval()
    data = Crops(tr, a.source, a.steps * a.batch, abs(a.fold), 1.0 if a.source == "image" else None,
                 *((24, 512) if a.feature else (DEPTH, CROP)))  # fmt: skip
    loader = DataLoader(data, a.batch, num_workers=a.workers, drop_last=True, prefetch_factor=4)
    start, hist, curve = time.time(), [], []
    for step, (x, y, m) in enumerate(loader):
        x, y, m = x.to(a.device), y.to(a.device), m.to(a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x).float()
        pixel = ((p - y).abs() * m).sum() / m.sum().clamp_min(1)
        loss, feat = pixel, torch.zeros(())
        if teacher is not None:
            with torch.no_grad():
                target = ctfm_features(teacher, y)
            got = ctfm_features(teacher, torch.where(m, p, torch.full_like(p, -1.024)))
            feat = sum(F.mse_loss(g, t) / t.var() for g, t in zip(got, target, strict=True)) / len(target)
            loss = a.feature * feat + a.pixel * pixel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append((pixel.item(), (((x - y).abs() * m).sum() / m.sum().clamp_min(1)).item(), feat.item()))
        if step % 100 == 99:
            h = np.mean(hist[-100:], 0)
            curve.append([step + 1, float(h[0]), float(h[1]), float(h[2])])
            print(a.name, name, step + 1, "mae HU", round(1000 * float(h[0]), 1), "input", round(1000 * float(h[1]), 1),
                  "feature", round(float(h[2]), 4), round(time.time() - start), flush=True)  # fmt: skip
    torch.save(model.state_dict(), ckpt / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps({
        "source": a.source, "feature": a.feature, "pixel": a.pixel, "steps": a.steps, "batch": a.batch, "lr": a.lr, "seconds": time.time() - start, "curve": curve,
        "train_patients": len(tr), "parameters": sum(p.numel() for p in model.parameters())}, indent=2) + "\n")  # fmt: skip


@torch.inference_mode()
def restore(model, v, noise, device, chunk=16, margin=2):
    """Whole volume at one dose -> restored HU (slices, 512, 512), int16."""
    n, out = len(v), []
    for a in range(0, n, chunk):
        lo, hi = max(a - margin, 0), min(a + chunk + margin, n)
        x, _, m = v.take(lo, hi, noise)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x[None, None].to(device))[0, 0].float()
        y = torch.where(m.to(device), 1000 * y, torch.full_like(y, -1024))
        out.append(y[a - lo : min(a + chunk, n) - lo].round().clamp(-1024, 3000).short().cpu())
    return torch.cat(out).numpy()


def apply(a):
    """Held-out patients: restored volumes, and their error against the scanner's routine-dose image."""
    name = f"fold{a.fold}" if a.fold >= 0 else "all"
    dest = ROOT / "data/processed" / a.name
    model = Restorer().to(a.device)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / a.name / f"{name}.pt", map_location=a.device, weights_only=True))
    model.eval()
    _, te = split(a)
    rows = []
    for p in te:
        v = Volumes(p, a.source)
        ref = scale(torch.from_numpy(np.ascontiguousarray(v.image[v.slices[0] : v.slices[-1] + 1]))) * 1000
        keep = torch.from_numpy(np.ascontiguousarray(v.image[v.slices[0] : v.slices[-1] + 1])) > -1500
        body = keep & (ref > -500)
        row = {"patient": p}
        (dest / p).mkdir(parents=True, exist_ok=True)
        for dose, noise in (("full", 0.0), ("low", 1.0)):
            r = restore(model, v, noise, a.device)
            np.save(dest / p / f"{dose}_dose.npy", r)
            x, _, _ = v.take(0, len(v), noise)
            for tag, e in (("restored", torch.from_numpy(r).float() - ref), ("input", (1000 * x).clamp(-1024, 3000) - ref)):
                row[f"{dose}_{tag}_mae_hu"] = e[keep].abs().mean().item()
                row[f"{dose}_{tag}_body_rmse_hu"] = e[body].pow(2).mean().sqrt().item()
        rows.append(row)
        print({k: (round(x, 1) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
    (ROOT / "results" / a.name / f"{name}_apply.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["train", "apply"])
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--name", default="raw_to_image_v1")
    p.add_argument("--source", choices=["raw", "image"], default="raw")
    p.add_argument("--feature", type=float, default=0.0, help="weight of the CT-FM feature loss (0: pixel loss on crops only)")
    p.add_argument("--pixel", type=float, default=2.0, help="weight of the pixel loss when --feature is set")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    {"train": train, "apply": apply}[a.mode](a)
