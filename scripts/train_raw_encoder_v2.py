'Detector-measurement encoder, version 2: physics back-projection, then a network.'

import importlib
import argparse
import functools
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
import train_raw_encoder as v1  # noqa: E402
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
BP = ROOT / "data/processed/ctpd_backprojected_v1"
DIM, GRID, IMAGE_SHAPE = v1.DIM, v1.GRID, v1.IMAGE_SHAPE
TEACH = v1.teach  
TEACHER_MODULES = {"swin": "teachers", "dale": "teachers_dale"}

BANK_VIEWS, BANK_VIEW_P, BANK_MAX_U, BANK_CLEAN = [1, 2, 4, 8], [0.4, 0.2, 0.2, 0.2], 2.0, 0.15
NO_THIN = set()  


COND_DIM = 5


@functools.lru_cache(maxsize=None)
def acquisition(patient):
    """Scanner header fields of the routine-dose projections (available for any raw-data export)."""
    m = json.loads((base.FULL / patient / "full_dose_projections.json").read_text())
    return (float(m["views_per_rotation"]), float(m["kvp"]), float(m["pitch"]), float(m["source_detector_mm"]),
            1.0 if str(m.get("flying_focal_spot", "")).upper() not in ("", "FFSNONE", "NONE") else 0.0)  # fmt: skip


@functools.lru_cache(maxsize=None)
def acquisition_vendor(patient):
    return json.loads((base.FULL / patient / "full_dose_projections.json").read_text())["manufacturer"].upper()


def acq_vector(patient, k=1):
    'Acquisition descriptor for --cond: views per rotation after keeping every k-th view, kVp, pitch,'
    v, kvp, pitch, sdd, ffs = acquisition(patient)
    return torch.tensor([np.log2(v / k / 1000.0), kvp / 100.0 - 1.1, pitch - 0.9, sdd / 1000.0 - 1.0, ffs], dtype=torch.float32)


class Recon:
    """Back-projected volumes of one patient (routine and one-tenth dose)."""

    def __init__(self, patient, split=False, denoised=None, denoised_full=False):
        m = json.loads((BP / patient / "meta.json").read_text())
        self.z = np.array(m["z_mm"])
        tail = "_halves" if split else ""  
        full = f"full_dose_{denoised}.npy" if denoised_full else f"full_dose{tail}.npy"
        self.full = np.load(BP / patient / full, mmap_mode="r")
        
        low = f"low_dose{tail}.npy" if denoised is None else f"low_dose_{denoised}.npy"
        self.low = np.load(BP / patient / low, mmap_mode="r")
        self.split = split

    def slab(self, z0, mirror, noise):
        keep = np.flatnonzero(np.abs(self.z - z0) <= base.HALF)
        s = (..., slice(keep[0], keep[-1] + 1), slice(None), slice(None))
        x = torch.from_numpy(np.ascontiguousarray(self.full[s])).float()
        if noise:
            x = x + noise * (torch.from_numpy(np.ascontiguousarray(self.low[s])).float() - x)
        if self.z[keep[0]] > self.z[keep[-1]]:
            x = x.flip(-3)
        x = (x.clamp(-1024, 2048) + 1024) / 3072
        if mirror:
            x = x.flip(-1)
        return F.interpolate(x.reshape(1, -1, *x.shape[-3:]), IMAGE_SHAPE, mode="trilinear", align_corners=False)[0]


class Bank(Recon):
    'Denoised back-projections at several dose levels and view fractions (train_sinogram_denoiser.py bank).'

    def __init__(self, patient, tag, train):
        m = json.loads((BP / patient / "meta.json").read_text())
        self.no_thin = any(patient[0] == r and acquisition_vendor(patient).startswith(v) for r, v in NO_THIN)
        self.z, self.dir, self.tag, self.train, self.split, self.files = np.array(m["z_mm"]), BP / patient, tag, train, False, {}

    def vol(self, level, k, s):
        if (level, k) not in self.files:
            self.files[level, k] = np.load(self.dir / f"bank_{self.tag}_{level}_v{k}.npy", mmap_mode="r")
        return torch.from_numpy(np.ascontiguousarray(self.files[level, k][s])).float()

    def slab(self, z0, mirror, noise):
        keep = np.flatnonzero(np.abs(self.z - z0) <= base.HALF)
        s, k, u = slice(keep[0], keep[-1] + 1), 1, float(noise)
        self.last_k = k
        if self.train:
            rng = np.random.default_rng([int(abs(z0) * 1000), int(noise * 1e6), int(mirror)])
            k = 1 if self.no_thin else int(rng.choice(BANK_VIEWS, p=BANK_VIEW_P))
            u = 0.0 if rng.random() < BANK_CLEAN else rng.uniform(0, min(BANK_MAX_U, 2) if k == 1 else 1)
            self.last_k = k
        if u <= 1:
            x = self.vol("full", k, s)
            x = x + u * (self.vol("low", k, s) - x) if u else x
        else:
            x = self.vol("low", k, s)
            x = x + (u - 1) * (self.vol("min", k, s) - x)
        if self.z[keep[0]] > self.z[keep[-1]]:
            x = x.flip(-3)
        x = (x.clamp(-1024, 2048) + 1024) / 3072
        if mirror:
            x = x.flip(-1)
        return F.interpolate(x[None, None], IMAGE_SHAPE, mode="trilinear", align_corners=False)[0]


class Pairs(Dataset):
    """Student input (back-projected measurements, or a scanner image) and the routine-dose image."""

    def __init__(self, images, student, table):
        self.images, self.student, self.table = images, student, table.reset_index(drop=True)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        r = self.table.iloc[i]
        s = self.student[r.patient]
        x = s.slab(r.z0, bool(r.mirror), float(r.noise)) if isinstance(s, Recon) else v1.teacher_slab(s, r.z0, bool(r.mirror))
        c = acq_vector(r.patient, getattr(s, "last_k", 1))
        return x, v1.teacher_slab(self.images[r.patient], r.z0, bool(r.mirror)), i, c


def field_of_view(x, y, rng, zoom=(0.8, 1.2), move=0.2):
    """The same random in-plane zoom and shift for both inputs; half the batch is left alone."""
    n = len(x)
    scale = torch.where(torch.rand(n, generator=rng) < 0.5, torch.ones(n), torch.empty(n).uniform_(*zoom, generator=rng))
    shift = (torch.rand(n, 2, generator=rng) - 0.5) * move * (scale != 1)[:, None]
    theta = torch.zeros(n, 3, 4)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 2, 2] = scale, scale, 1
    theta[:, 0, 3], theta[:, 1, 3] = shift[:, 0], shift[:, 1]
    g = F.affine_grid(theta.to(x.device), x.shape, align_corners=False)
    return (F.grid_sample(x, g, padding_mode="zeros", align_corners=False),
            F.grid_sample(y, g, padding_mode="zeros", align_corners=False))  # fmt: skip


class Encoder(nn.Module):
    """Image-encoder architecture; forward returns slab (B, 512) and regional (B, 16, 512) embeddings."""

    def __init__(self, device, channels=1, cond=False):
        super().__init__()
        from ct_pilot import load_model

        
        
        self.film = None
        if cond:
            self.film = nn.Sequential(nn.Linear(COND_DIM, 128), nn.SiLU(), nn.Linear(128, 2 * DIM)).to(device)
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

        self.net = load_model(device)
        if channels > 1:  
            old = self.net.conv_init
            new = type(old)(channels, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
            new.weight.data = old.weight.data.repeat(1, channels, 1, 1, 1) / channels
            if old.bias is not None:
                new.bias.data = old.bias.data.clone()
            self.net.conv_init = new.to(device)

    def forward(self, x, c=None):
        h = self.net(x)[-1].float()
        if self.film is not None:
            assert c is not None, "a conditioned encoder needs the acquisition descriptor"
            g, b = self.film(c.float()).chunk(2, -1)
            h = h * (1 + g[:, :, None, None, None]) + b[:, :, None, None, None]
        return h.mean((2, 3, 4)), F.adaptive_avg_pool3d(h, (1, GRID, GRID)).flatten(2).transpose(1, 2)


def draw(scans, frame, n, rng, max_noise, fixed=None, snap=0.0):
    'snap: share of slabs whose edge lies exactly on a slice position (--snap-z). The held-out grid (12 mm steps'
    rows = []
    for _ in range(n):
        p = frame.patient.iloc[rng.integers(len(frame))]
        noise = fixed if fixed is not None else 0.0 if rng.random() < 0.2 else rng.uniform(0, max_noise)
        z0 = rng.uniform(scans[p].lo, scans[p].hi)
        if snap and rng.random() < snap:
            z = np.asarray(scans[p].z, dtype=float)
            edge = np.concatenate([z + base.HALF, z - base.HALF])
            edge = edge[(edge >= scans[p].lo) & (edge <= scans[p].hi)]
            if len(edge):
                z0 = float(edge[np.abs(edge - z0).argmin()])  
        rows.append({"patient": p, "z0": z0, "mirror": int(rng.integers(2)), "noise": noise})
    return pd.DataFrame(rows)


def run(a):
    out, ckpt = ROOT / "results" / a.name, ROOT / "checkpoints" / a.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    name = f"fold{a.fold}" if a.fold >= 0 else "all"
    print(f"Starting {a.name} {name}", flush=True)
    frame = pd.concat([base.patients(body=b)[0] for b in a.body], ignore_index=True)  
    frame = base.split(frame, a.fold)  
    has_low = lambda p: (base.FULL / p / "low_dose_images.json").exists()  # noqa: E731
    train, test = frame[frame.fold != a.fold], frame[frame.fold == a.fold]
    if a.source == "image" or a.matched:  
        train = train[train.patient.map(has_low)]
    if a.limit:
        train, test = train.head(a.limit), test.head(max(2, a.limit // 4))
    from ct_pilot import load_model

    if a.teacher != "ctfm":  
        teachers = importlib.import_module(TEACHER_MODULES[a.teacher])
        teacher = teachers.teacher(a.device)
    else:
        teacher = load_model(a.device).requires_grad_(False).eval()
    split = a.source == "split"
    dn = f"{a.denoised_tag}{a.fold}" if a.denoised else None
    if a.teacher != "ctfm":
        model = teachers.Student().to(a.device).to(memory_format=torch.channels_last_3d)
    else:
        model = Encoder(a.device, 2 if split else 1, cond=a.cond).to(memory_format=torch.channels_last_3d)
    weights = ckpt / f"{name}.pt"
    if weights.exists() and not a.limit:
        model.load_state_dict(torch.load(weights, map_location=a.device, weights_only=True))
    else:
        if a.init:
            model.load_state_dict(torch.load(a.init, map_location=a.device, weights_only=True), strict=not a.cond)
        seed = abs(a.fold) if a.seed is None else a.seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed)
        images = {p: base.Scan(p, "image", "full") for p in train.patient}
        recon = (lambda p, tr: Bank(p, f"{a.bank}{a.fold}", tr)) if a.bank else (lambda p, tr: Recon(p, split, dn, a.denoised_full))  # noqa: E731
        student = {p: base.Scan(p, "image", "low") if a.source == "image" else recon(p, True) for p in train.patient}
        t = v1.draw(images, train, a.stats, rng)
        s, r = [], []
        for image, _ in DataLoader(v1.ImagesOnly(images, t), 16, num_workers=a.workers):
            u, w = TEACH(teacher, image.to(a.device))
            s.append(u)
            r.append(w.flatten(0, 1))
        s, r = torch.cat(s), torch.cat(r)
        sm, ss, rm, rs = s.mean(0), s.std(0).clamp_min(1e-4), r.mean(0), r.std(0).clamp_min(1e-4)

        table = draw(images, train, a.steps * a.batch, rng, a.max_noise, 1.0 if a.matched else None, a.snap_z)
        opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
        start, losses, curve, first = time.time(), [], [], 0
        
        resume = ckpt / f"{name}.resume.pt"
        if resume.exists() and not a.limit:
            r = torch.load(resume, map_location=a.device, weights_only=False)
            model.load_state_dict(r["model"])
            opt.load_state_dict(r["opt"])
            sched.load_state_dict(r["sched"])
            gen.set_state(r["gen"].cpu())
            first, curve = r["step"], r["curve"]
            print("resumed", resume, "at step", first, flush=True)
        loader = DataLoader(Pairs(images, student, table.iloc[first * a.batch :]), a.batch, num_workers=a.workers, drop_last=True,
                            persistent_workers=True, prefetch_factor=4)  # fmt: skip
        model.train()
        for step, (x, image, _, c) in enumerate(loader, start=first):
            x, image = field_of_view(x.to(a.device), image.to(a.device), gen, a.zoom, a.move)
            ts, tr = TEACH(teacher, image)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ps, pr = model(x, c.to(a.device))
            ls, lr = F.mse_loss((ps - sm) / ss, (ts - sm) / ss), F.mse_loss((pr - rm) / rs, (tr - rm) / rs)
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
                print(a.name, name, step + 1, round(float(m[0]), 4), round(float(m[1]), 4), round(time.time() - start), flush=True)
            if (step + 1) % a.save_every == 0 and step + 1 < a.steps and not a.limit:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(),
                            "step": step + 1, "curve": curve}, resume.with_suffix(".tmp"))  # fmt: skip
                resume.with_suffix(".tmp").replace(resume)
        if not a.limit or a.limit_save:
            weights_tmp = weights.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), weights_tmp)
            metrics = out / f"{name}.json"
            metrics_tmp = metrics.with_suffix(".json.tmp")
            metrics_tmp.write_text(json.dumps({
                "source": a.source, "steps": a.steps, "batch": a.batch, "lr": a.lr, "max_noise": a.max_noise,
                "seconds": time.time() - start, "curve": curve, "train_patients": len(train),
                "parameters": sum(p.numel() for p in model.parameters())}, indent=2) + "\n")  # fmt: skip
            metrics_tmp.replace(metrics)
            weights_tmp.replace(weights)
            resume.unlink(missing_ok=True)

    if a.test_body:
        other = base.split(pd.concat([base.patients(body=b)[0] for b in a.test_body], ignore_index=True), a.fold)
        test = other if a.fold < 0 else other[other.fold == a.fold]
        out = ROOT / "results" / f"{a.name}_on_{a.test_body}"
        out.mkdir(parents=True, exist_ok=True)
        name = name.replace("all", "fold_all")
    if a.apparent and a.fold < 0:  
        test, name = frame, "all_apparent"
    if not len(test):  
        return
    
    model.eval()
    images = {p: base.Scan(p, "image", "full") for p in test.patient}
    low = {p: base.Scan(p, "image", "low") for p in test.patient if has_low(p)}
    t = v1.grid(images, test).assign(noise=0.0)
    n = len(t)
    res = {"patient": t.patient.to_numpy().astype(str), "z0": t.z0.to_numpy(),
           "fraction": np.concatenate([np.linspace(0, 1, k) for k in t.groupby("patient", sort=False).size()])}  # fmt: skip
    for k in ("image_full", "image_low", "raw_full", "raw_low"):
        res[k] = np.full((n, DIM), np.nan, np.float32)
        res[f"{k}_regions"] = np.full((n, GRID * GRID, DIM), np.nan, np.float16)

    def put(key, idx, s, r):
        res[key][idx] = s.float().cpu().numpy()
        res[f"{key}_regions"][idx] = r.float().cpu().numpy()

    with torch.inference_mode():
        for dose, noise in (("full", 0.0), ("low", 1.0)):
            if a.source != "image":
                make = (lambda p: Bank(p, f"{a.bank}{a.fold}", False)) if a.bank else (lambda p: Recon(p, split, dn, a.denoised_full))  # noqa: E731
                student, td = {p: make(p) for p in test.patient}, t.assign(noise=noise)
            elif dose == "full":
                student, td = images, t
            else:
                student, td = low, t[t.patient.isin(low)]
            rows = td.index.to_numpy()
            for x, image, i, c in DataLoader(Pairs(images, student, td), 16, num_workers=a.workers):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    put(f"raw_{dose}", rows[i.numpy()], *model(x.to(a.device), c.to(a.device)))
                if dose == "full":
                    put("image_full", rows[i.numpy()], *TEACH(teacher, image.to(a.device)))
        tl = t[t.patient.isin(low)]
        for image, i in DataLoader(v1.ImagesOnly(low, tl), 16, num_workers=a.workers):
            put("image_low", tl.index.to_numpy()[i.numpy()], *TEACH(teacher, image.to(a.device)))
    e = res["raw_full"] - res["image_full"]
    print("held-out slabs", n, "rmse", float(np.sqrt(np.nanmean(e**2))), "target sd", float(res["image_full"].std(0).mean()), flush=True)
    if not a.limit or a.limit_save:
        predictions = out / f"{name}.npz"
        predictions_tmp = predictions.with_suffix(".tmp.npz")
        np.savez_compressed(predictions_tmp, **res)
        predictions_tmp.replace(predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--name", default="raw_encoder_v2")
    p.add_argument("--source", choices=["raw", "split", "image"], default="raw")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-noise", type=float, default=1.3)
    p.add_argument("--zoom", type=float, nargs=2, default=(0.8, 1.2), help="range of random field-of-view scaling")
    p.add_argument("--move", type=float, default=0.2, help="random shift range, as a fraction of half the field of view")
    p.add_argument("--body", default="C", help="body regions by patient-identifier letter: C chest, L abdomen, CL both")
    p.add_argument("--test-body", default=None, help="evaluate on these regions instead (e.g. a chest model on abdomen)")
    p.add_argument("--denoised", action="store_true", help="reduced-dose input from denoised measurements (same fold's denoiser)")
    p.add_argument("--denoised-tag", default="dn", help="which denoiser's files: low_dose_<tag><fold>.npy")
    p.add_argument("--denoised-full", action="store_true", help="with --denoised: the routine-dose input is denoised too")
    p.add_argument("--bank", default="", help="train on the denoised bank with this tag (dose down to 2.5%%, thinned views)")
    p.add_argument("--bank-views", type=int, nargs="+", default=None, help="bank training: view fractions to draw (default 1 2 4 8)")
    p.add_argument("--bank-max-dose-level", type=float, default=None, help="bank training: 1 stops at the supplied low dose, 2 reaches 2.5%%")
    p.add_argument("--no-thin", nargs="+", default=[], help="bank training: groups without thinned views, as REGION:MANUFACTURER (e.g. L:SIEMENS)")
    p.add_argument("--bank-clean", type=float, default=None, help="bank training: share of slabs at routine dose (default 0.15)")
    p.add_argument("--apparent", action="store_true", help="with --fold -1: also score every training patient (apparent performance)")
    p.add_argument("--teacher", default="ctfm", choices=["ctfm", *TEACHER_MODULES], help="image foundation model to read into")
    p.add_argument("--save-every", type=int, default=500, help="steps between resumable training states")
    p.add_argument("--cond", action="store_true", help="condition the encoder on the scanner header (acquisition descriptor)")
    p.add_argument("--init", default="", help="start from this checkpoint instead of the image encoder")
    p.add_argument("--seed", type=int, default=None, help="training seed (default: the fold number)")
    p.add_argument("--snap-z", type=float, default=0.0, help="share of training slabs with an edge exactly on a slice (as on the held-out grid)")
    p.add_argument("--matched", action="store_true", help="train like the image control: same 50 patients, one-tenth dose only")
    p.add_argument("--stats", type=int, default=800)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0, help="smoke test on this many training patients; writes nothing")
    p.add_argument("--limit-save", action="store_true", help="with --limit: write the checkpoint and results anyway (throw-away --name)")
    args = p.parse_args()
    if args.teacher != "ctfm":
        teachers = importlib.import_module(TEACHER_MODULES[args.teacher])
        TEACH, DIM = teachers.teach, teachers.DIM
    if args.bank_views:
        BANK_VIEWS = args.bank_views
        BANK_VIEW_P = [0.4] + [0.6 / (len(BANK_VIEWS) - 1)] * (len(BANK_VIEWS) - 1) if len(BANK_VIEWS) > 1 else [1.0]
    if args.bank_max_dose_level is not None:
        BANK_MAX_U = args.bank_max_dose_level
    NO_THIN = {tuple(g.split(":")) for g in args.no_thin}
    if args.bank_clean is not None:
        BANK_CLEAN = args.bank_clean
    run(args)
