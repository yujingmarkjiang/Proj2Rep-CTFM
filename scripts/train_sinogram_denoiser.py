'Noise reduction on the detector measurements, before back-projection.'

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
PAIR = bp.PAIR
CKPT = ROOT / "checkpoints/sinogram_denoiser_v1"
OUT = ROOT / "results/sinogram_denoiser_v1"
VIEWS, ROWS, COLS = 24, 32, 512  
SCALE, TOP = 4.0, 12.0  


SUPPLIED = {"C": 0.10, "L": 0.25}  
BANK = [("full", 1), ("low", 1), ("min", 1), ("full", 2), ("low", 2), ("full", 4), ("low", 4), ("full", 8), ("low", 8)]
MIN_DOSE = 0.025  


def noise_scale(patient, fraction):
    """Multiple of the supplied noise (low minus routine) whose variance matches `fraction` of routine dose."""
    f0 = SUPPLIED[patient[0]]
    return float(np.sqrt((1 / fraction - 1) / (1 / f0 - 1)))


class Crops(Dataset):
    def __init__(self, patients, n, seed, robust=False, first=0):
        'robust: also train on every 2nd, 4th or 8th view and on dose down to 2% of routine.'
        self.patients, self.n, self.seed, self.robust, self.first = list(patients), n, seed, robust, first

    def __len__(self):
        return self.n - self.first

    def __getitem__(self, i):
        i += self.first
        rng = np.random.default_rng((self.seed, i))
        p = self.patients[rng.integers(len(self.patients))]
        full = np.load(PAIR / p / "full_dose_projections.npy", mmap_mode="r")
        low = np.load(PAIR / p / "low_dose_projections.npy", mmap_mode="r")
        v, r, c = (rng.integers(0, s - k + 1) for s, k in zip(full.shape, (VIEWS, min(ROWS, full.shape[1]), COLS), strict=True))
        k = int(rng.choice([1, 1, 2, 4, 8])) if self.robust else 1
        v = int(rng.integers(0, full.shape[0] - VIEWS * k + 1))
        s = (slice(v, v + VIEWS * k, k), slice(r, r + ROWS), slice(c, c + COLS))
        y, x = torch.from_numpy(full[s].astype(np.float32)), torch.from_numpy(low[s].astype(np.float32))
        if self.robust:
            a = 0.0 if rng.random() < 0.1 else noise_scale(p, float(np.exp(rng.uniform(np.log(0.02), np.log(0.6)))))
        else:
            a = 0.0 if rng.random() < 0.1 else rng.uniform(0.2, 1.5)
        x = y + a * (x - y)
        for d in (0, 1, 2):
            if rng.random() < 0.5:
                x, y = x.flip(d), y.flip(d)
        return x[None], y[None]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv3d(c, c, 3, padding=1), nn.Conv3d(c, c, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(F.silu(self.n2(self.a(F.silu(self.n1(x))))))


class Denoiser(nn.Module):
    """Two-level residual network; the coarse level halves views and columns, not rows."""

    def __init__(self, c=48):
        super().__init__()
        self.stem = nn.Conv3d(1, c, 3, padding=1)
        self.fine1 = nn.Sequential(Block(c), Block(c))
        self.down = nn.Conv3d(c, 2 * c, (2, 1, 2), stride=(2, 1, 2))
        self.coarse = nn.Sequential(*[Block(2 * c) for _ in range(4)])
        self.up = nn.ConvTranspose3d(2 * c, c, (2, 1, 2), stride=(2, 1, 2))
        self.fine2 = nn.Sequential(Block(c), Block(c))
        self.head = nn.Conv3d(c, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        """x: (B, 1, views, rows, columns) line integrals; views and columns must be even."""
        u = x.clamp(-1, TOP) / SCALE
        h = self.fine1(self.stem(u))
        h = self.fine2(h + self.up(self.coarse(self.down(h))))
        return (u + self.head(h)) * SCALE


def ramp_columns(x, kernel):
    """Ramp filter along detector columns (short kernel; the loss only needs its shape)."""
    return F.conv1d(x.reshape(-1, 1, x.shape[-1]), kernel[None, None], padding=len(kernel) // 2).reshape(x.shape)


def short_ramp(device, n=31):
    k = torch.arange(-n, n + 1, device=device, dtype=torch.float32)
    w = torch.zeros_like(k)
    odd = k.abs() % 2 == 1
    w[odd] = -1 / (torch.pi * k[odd]) ** 2
    w[n] = 0.25
    return w * 4  


BODY = "C"  
PATIENTS = None  


def folds(fold):
    import pandas as pd

    frame = pd.concat([base.patients(body=b)[0] for b in BODY], ignore_index=True)
    frame = base.split(frame, fold)  
    if PATIENTS:
        frame = frame[frame.patient.isin(PATIENTS)]
    return frame[frame.fold != fold].patient.tolist(), frame[frame.fold == fold].patient.tolist(), frame.patient.tolist()


def load(fold, device):
    model = Denoiser().to(device)
    model.load_state_dict(torch.load(CKPT / f"fold{fold}.pt", map_location=device, weights_only=True))
    return model.eval()


@torch.inference_mode()
def denoise_scan(model, low, device, chunk=96, margin=8):
    """Whole scan (V, rows, cols) -> denoised float16 array, in overlapping view chunks."""
    v, _, c = low.shape
    out = np.empty(low.shape, np.float16)
    pad_c = c % 2
    for a in range(0, v, chunk):
        lo, hi = max(a - margin, 0), min(a + chunk + margin, v)
        hi -= (hi - lo) % 2
        if hi <= a:  
            lo, hi = max(v - 2 * margin, 0), v - (v - max(v - 2 * margin, 0)) % 2
        x = torch.from_numpy(low[lo:hi].astype(np.float32)).to(device)[None, None]
        x = F.pad(x, (0, pad_c)) if pad_c else x
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x)[0, 0, :, :, :c].float()
        stop = min(a + chunk, hi)
        out[a:stop] = y[a - lo : stop - lo].cpu().numpy()
        if stop < min(a + chunk, v):  
            out[stop : min(a + chunk, v)] = low[stop : min(a + chunk, v)]
    return out


def train(a):
    CKPT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tr, te, _ = folds(a.fold)
    name = f"fold{a.fold}"
    torch.manual_seed(abs(a.fold))
    model = Denoiser().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    start, hist, curve, first = time.time(), [], [], 0
    
    resume = CKPT / f"{name}.resume.pt"
    if resume.exists():
        r = torch.load(resume, map_location=a.device, weights_only=False)
        assert r["steps"] == a.steps, f"{resume} belongs to a run of {r['steps']} steps"
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        first, curve = r["step"], r["curve"]
        print("resumed", resume, "at step", first, flush=True)
    loader = DataLoader(Crops(tr, a.steps * a.batch, abs(a.fold), a.robust, first * a.batch), a.batch, num_workers=a.workers,
                        drop_last=True)  # fmt: skip
    kernel = short_ramp(a.device)
    for step, (x, y) in enumerate(loader, start=first):
        x, y = x.to(a.device), y.to(a.device).clamp(-1, TOP)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x).float()
        raw = F.l1_loss(p, y)
        filt = F.l1_loss(ramp_columns(p, kernel), ramp_columns(y, kernel))
        loss = raw + filt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        base_err = F.l1_loss(x.clamp(-1, TOP), y).item()
        hist.append((raw.item(), filt.item(), base_err))
        if step % 100 == 99:
            m = np.mean(hist[-100:], 0)
            curve.append([step + 1, *map(float, m)])
            print(name, step + 1, *(round(float(v), 4) for v in m), round(time.time() - start), flush=True)
        if (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1,
                        "steps": a.steps, "curve": curve}, resume.with_suffix(".tmp"))  # fmt: skip
            resume.with_suffix(".tmp").replace(resume)
    torch.save(model.state_dict(), CKPT / f"{name}.pt")
    resume.unlink(missing_ok=True)
    report = {"steps": a.steps, "batch": a.batch, "seconds": time.time() - start, "curve": curve,
              "parameters": sum(p.numel() for p in model.parameters()), "train_patients": len(tr)}  # fmt: skip
    if te:  
        model.eval()
        rows = []
        for p in te:
            geo = bp.Geometry(p)
            full = np.load(PAIR / p / "full_dose_projections.npy", mmap_mode="r")
            low = np.load(PAIR / p / "low_dose_projections.npy", mmap_mode="r")
            dn = denoise_scan(model, low, a.device)
            v = bp.valid_slices(geo)
            zs = geo.image_z[v[np.linspace(0, len(v) - 1, 8).astype(int)]]
            ref = bp.backproject(geo, full, zs, a.device).clamp(-1024, 2048)
            body = ref > -500
            e = lambda d: (bp.backproject(geo, d, zs, a.device).clamp(-1024, 2048) - ref)  # noqa: E731
            el, ed = e(low), e(dn)
            mid = slice(len(full) // 2 - 100, len(full) // 2 + 100)
            f = full[mid].astype(np.float32)
            rows.append({"patient": p, "vendor": geo.vendor,
                         "measurement_mae_low": float(np.abs(low[mid].astype(np.float32) - f).mean()),
                         "measurement_mae_denoised": float(np.abs(dn[mid].astype(np.float32) - f).mean()),
                         "image_rmse_hu_low": el.pow(2).mean().sqrt().item(), "image_rmse_hu_denoised": ed.pow(2).mean().sqrt().item(),
                         "body_rmse_hu_low": el[body].pow(2).mean().sqrt().item(),
                         "body_rmse_hu_denoised": ed[body].pow(2).mean().sqrt().item()})  # fmt: skip
            print(rows[-1], flush=True)
        report["held_out"] = rows
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


def apply(a):
    model = load(a.fold, a.device)
    _, _, everyone = folds(a.fold)
    for p in everyone[a.part :: a.parts]:
        path = (bp.FINE if a.size == 512 else bp.OUT) / p / f"{a.dose}_dose_{a.tag}{a.fold}.npy"
        if path.exists():
            continue
        geo = bp.Geometry(p, a.size)
        low = np.load(PAIR / p / f"{a.dose}_dose_projections.npy", mmap_mode="r")
        dn = denoise_scan(model, low, a.device)
        zs = geo.image_z[bp.valid_slices(geo)]
        r = torch.cat([bp.thick(geo, dn, zs[i : i + 8], a.device) for i in range(0, len(zs), 8)])
        np.save(path.with_suffix(".tmp.npy"), r.clamp(-2000, 6000).round().short().cpu().numpy())
        path.with_suffix(".tmp.npy").replace(path)
        print(p, geo.vendor, len(zs), flush=True)


def link_plain(p, tag, paths, folds_=(-1, 0, 1, 2, 3, 4)):
    """bank_<tag><fold>_<dose>_v<k>.npy -> the fold-free plain file, for every fold."""
    for (d, k), src in paths.items():
        if src.exists():
            for f in folds_:
                dst = bp.OUT / p / f"bank_{tag}{f}_{d}_v{k}.npy"
                if not dst.exists():
                    dst.symlink_to(src.name)


def bank(a):
    'Denoised back-projections of every patient at the dose levels and view fractions in BANK.'
    model = None if a.plain else load(a.fold, a.device)
    _, te, everyone = folds(a.fold)
    
    link_folds = (-1, 0, 1, 2, 3, 4) + ((a.fold,) if a.fold in base.LOMO else ())
    for p in everyone[a.part :: a.parts]:
        conditions = [(d, int(k)) for d, k in (c.split(":") for c in a.conditions)] if a.conditions else BANK
        if a.test_conditions and p in te:  
            conditions = [(d, int(k)) for d, k in (c.split(":") for c in a.test_conditions)]
        if any(p[0] == r and bp.Geometry(p).vendor == v[:2].upper() for r, v in (g.split(":") for g in a.no_thin)):
            conditions = [(d, k) for d, k in conditions if k == 1]  
        paths = {(d, k): bp.OUT / p / (f"bank_{a.tag}{d}_v{k}.npy" if a.plain else f"bank_{a.tag}{a.fold}_{d}_v{k}.npy")
                 for d, k in conditions}  # fmt: skip
        if a.plain:
            link_plain(p, a.tag, paths, link_folds)
        if all(q.exists() for q in paths.values()):
            continue
        geo = bp.Geometry(p)
        full = np.load(PAIR / p / "full_dose_projections.npy").astype(np.float32)
        noise = np.load(PAIR / p / "low_dose_projections.npy").astype(np.float32) - full
        zs = geo.image_z[bp.valid_slices(geo)]
        for (d, k), path in paths.items():
            if path.exists():
                continue
            s = {"full": 0.0, "low": 1.0, "min": noise_scale(p, MIN_DOSE)}[d]
            data = np.ascontiguousarray((full + s * noise if s else full)[::k])
            g = bp.sparse(geo, k) if k > 1 else geo
            dn = data if a.plain else denoise_scan(model, data, a.device)
            r = torch.cat([bp.thick(g, dn, zs[i : i + 8], a.device) for i in range(0, len(zs), 8)])
            np.save(path.with_suffix(".tmp.npy"), r.clamp(-2000, 6000).round().short().cpu().numpy())
            path.with_suffix(".tmp.npy").replace(path)
        if a.plain:
            link_plain(p, a.tag, paths, link_folds)
        print(p, geo.vendor, len(zs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["train", "apply", "bank"])
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--size", type=int, default=256, choices=[256, 512], help="apply: pixels per side of the back-projection")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--body", default="C", help="C chest, L abdomen, CL both")
    p.add_argument("--name", default="sinogram_denoiser_v1")
    p.add_argument("--tag", default="dn", help="apply: output files are <dose>_dose_<tag><fold>.npy")
    p.add_argument("--dose", default="low", choices=["low", "full"], help="apply: which scan to denoise (one-tenth or routine dose)")
    p.add_argument("--no-thin", nargs="+", default=[], help="bank: skip thinned views for these REGION:MANUFACTURER groups (e.g. L:SIEMENS)")
    p.add_argument("--plain", action="store_true", help="bank: no denoiser (image-route comparator); fold-independent")
    p.add_argument("--conditions", nargs="+", default=None, help="bank: only these dose:views conditions (e.g. full:1 low:1); default all of BANK")
    p.add_argument("--robust", action="store_true", help="train: include thinned views and dose down to 2%% of routine")
    p.add_argument("--save-every", type=int, default=500, help="train: steps between resumable training states")
    p.add_argument("--test-conditions", nargs="+", default=None, help="bank: the fold's test patients get only these dose:views conditions")
    p.add_argument("--patients", nargs="+", default=None, help="only these patients (smoke tests)")
    a = p.parse_args()
    BODY, CKPT, OUT, PATIENTS = a.body, ROOT / "checkpoints" / a.name, ROOT / "results" / a.name, a.patients
    {"train": train, "apply": apply, "bank": bank}[a.mode](a)
