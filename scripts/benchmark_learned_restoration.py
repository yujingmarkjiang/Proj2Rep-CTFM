'Published learned image-domain restoration networks as comparators of the measurement route.'

import argparse
import warnings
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

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")  
ROOT = base.ROOT
BP = ROOT / "data/processed/ctpd_backprojected_v1"
NAME = "benchmark_learned"
METHODS = ["redcnn", "fbpconvnet", "wganvgg", "wganvgg_v2"]
V2_PRE, V2_CRITIC = 2000, 50  
REF = "raw_encoder_v10"  
IMAGE_ROUTE = "plain_encoder_v10"  
VIEWS, VIEW_P, CLEAN = [1, 2, 4, 8], [0.4, 0.2, 0.2, 0.2], 0.15  
BOOT = 1000


def out_dir():
    return ROOT / "results" / NAME


def ckpt_dir(method):
    return ROOT / "checkpoints" / NAME / method


def scale(hu):
    return (hu.clamp(-1024, 2048) + 1024) / 3072


def unscale(x):
    return x * 3072 - 1024



class REDCNN(nn.Module):
    'Re-implementation following Chen et al., "Low-dose CT with a residual encoder-decoder convolutional neural'

    def __init__(self, ch=96):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv2d(1 if i == 0 else ch, ch, 5) for i in range(5)])
        self.deconv = nn.ModuleList([nn.ConvTranspose2d(ch, 1 if i == 4 else ch, 5) for i in range(5)])

    def forward(self, x):
        r1 = x
        h = F.relu(self.conv[0](x))
        h = r2 = F.relu(self.conv[1](h))
        h = F.relu(self.conv[2](h))
        h = r3 = F.relu(self.conv[3](h))
        h = F.relu(self.conv[4](h))
        h = F.relu(self.deconv[0](h) + r3)
        h = F.relu(self.deconv[1](h))
        h = F.relu(self.deconv[2](h) + r2)
        h = F.relu(self.deconv[3](h))
        return F.relu(self.deconv[4](h).float() + r1.float())  


class FBPConvNet(nn.Module):
    'Re-implementation following Jin et al., "Deep convolutional neural network for inverse problems in imaging",'

    def __init__(self, ch=(64, 128, 256, 512, 1024)):
        super().__init__()

        def block(i, o, n=2):
            layers = []
            for k in range(n):
                layers += [nn.Conv2d(i if k == 0 else o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            return nn.Sequential(*layers)

        self.down = nn.ModuleList([block(1, ch[0], 3)] + [block(ch[i - 1], ch[i]) for i in range(1, len(ch))])
        self.up = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2, bias=False), nn.BatchNorm2d(ch[i - 1]),
                                               nn.ReLU(inplace=True)) for i in range(len(ch) - 1, 0, -1)])  # fmt: skip
        self.dec = nn.ModuleList([block(2 * ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.last = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        h, skips = x, []
        for i, d in enumerate(self.down):
            h = d(h if i == 0 else F.max_pool2d(h, 2))
            skips.append(h)
        skips.pop()
        for u, d in zip(self.up, self.dec, strict=True):
            h = d(torch.cat([u(h), skips.pop()], 1))
        return self.last(h).float() + x.float()


class WGANGenerator(nn.Module):
    'Generator of WGAN-VGG, re-implementation following Yang et al., "Low-dose CT image denoising using a'

    def __init__(self, ch=32):
        super().__init__()
        self.net = nn.Sequential(*[m for i in range(8) for m in (nn.Conv2d(1 if i == 0 else ch, 1 if i == 7 else ch, 3, padding=1), nn.ReLU())])

    def forward(self, x):
        return self.net(x)


class WGANCritic(nn.Module):
    'Critic of WGAN-VGG (Yang et al. 2018): six 3 x 3 convolutions (64, 64, 128, 128, 256, 256 channels, stride 1 and 2'

    def __init__(self):
        super().__init__()
        layers, i = [], 1
        for o, s in ((64, 1), (64, 2), (128, 1), (128, 2), (256, 1), (256, 2)):
            layers += [nn.Conv2d(i, o, 3, s, 1), nn.LeakyReLU(0.2)]
            i = o
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(256 * 8 * 8, 1024), nn.LeakyReLU(0.2), nn.Linear(1024, 1))

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


class Perceptual(nn.Module):
    """VGG-19 (torchvision, ImageNet weights) up to its 16th convolution; grey image repeated to three channels."""

    def __init__(self):
        super().__init__()
        import torchvision

        self.net = torchvision.models.vgg19(weights="IMAGENET1K_V1").features[:35].eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x.repeat(1, 3, 1, 1) - self.mean) / self.std)


def make(method):
    return {"redcnn": REDCNN, "fbpconvnet": FBPConvNet, "wganvgg": WGANGenerator, "wganvgg_v2": WGANGenerator}[method]()



class Patient:
    def __init__(self, patient):
        self.patient, self.dir = patient, BP / patient
        self.z = np.array(json.loads((self.dir / "meta.json").read_text())["z_mm"])
        iz = np.array(json.loads((base.FULL / patient / "full_dose_images.json").read_text())["z_mm"])
        self.match = np.abs(iz[None] - self.z[:, None]).argmin(1)  
        gap = np.abs(iz[self.match] - self.z).max()
        assert gap < 0.05, (patient, gap)
        
        self.views = [k for k in VIEWS if all((self.dir / f"bank_pl_{lv}_v{k}.npy").exists() for lv in ("full", "low"))]
        assert 1 in self.views, patient
        self.p = np.array([VIEW_P[VIEWS.index(k)] for k in self.views])
        self.p = self.p / self.p.sum()
        self.files = {}

    def vol(self, level, k):
        if (level, k) not in self.files:
            self.files[level, k] = np.load(self.dir / f"bank_pl_{level}_v{k}.npy", mmap_mode="r")
        return self.files[level, k]

    def scanner(self):
        if "scanner" not in self.files:
            self.files["scanner"] = np.load(base.FULL / self.patient / "full_dose_images.npy", mmap_mode="r")
        return self.files["scanner"]

    def pair(self, j, k=1, u=0.0):
        """Input and target of slice j, scaled to [0, 1], (256, 256) each; no-data pixels of the scanner image are air in both."""
        x = torch.from_numpy(np.ascontiguousarray(self.vol("full", k)[j])).float()
        if u:
            x = x + u * (torch.from_numpy(np.ascontiguousarray(self.vol("low", k)[j])).float() - x)
        y = torch.from_numpy(np.ascontiguousarray(self.scanner()[self.match[j]])).float()
        y = F.avg_pool2d(y[None, None], y.shape[-1] // x.shape[-1])[0, 0]
        blank = y < -1500
        return scale(x).masked_fill(blank, 0.0), scale(y).masked_fill(blank, 0.0)


class Slices(Dataset):
    """Sample i is fixed by (seed, i): a resumed run continues the same sequence."""

    def __init__(self, patients, n, seed):
        self.patients, self.n, self.seed = [Patient(p) for p in patients], n, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        s = self.patients[rng.integers(len(self.patients))]
        k = int(rng.choice(s.views, p=s.p))
        u = 0.0 if rng.random() < CLEAN else float(rng.uniform(0, 1))
        x, y = s.pair(int(rng.integers(len(s.z))), k, u)
        if rng.integers(2):
            x, y = x.flip(-1), y.flip(-1)
        return x[None], y[None]


def frame_all():
    return pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True)  



def check(a):
    'Correlation between the pooled scanner image and the routine-dose back-projection (both clipped) on every 8th slice.'
    frame = frame_all()
    ids = frame.patient.tolist()
    if a.limit:
        ids = ids[:: max(1, len(ids) // a.limit)]
    corr = lambda u, v: float(np.corrcoef(u.flatten().numpy(), v.flatten().numpy())[0, 1])  # noqa: E731
    rows = []
    for p in ids:
        s = Patient(p)
        js = list(range(4, len(s.z) - 4, 8))
        xs, ys = zip(*[s.pair(j) for j in js], strict=True)
        x, y = torch.stack(xs), torch.stack(ys)
        row = {"patient": p, "slices": len(s.z), "views_on_disk": " ".join(map(str, s.views)), "correlation": corr(x, y),
               "rmse_hu": float(((x - y) ** 2).mean().sqrt() * 3072)}  # fmt: skip
        if row["correlation"] <= 0.9:  
            moved = [corr(torch.roll(x, (dy, dx), (1, 2)), y) for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2))]
            moved += [corr(torch.stack([s.pair(j + dz)[0] for j in js]), y) for dz in (-2, 2)]
            row["best_correlation_after_shift"] = max(moved)  
        rows.append(row)
        print(row, flush=True)
    d = pd.DataFrame(rows)
    out_dir().mkdir(parents=True, exist_ok=True)
    d.to_csv(out_dir() / "alignment.csv", index=False)
    low = d[d.correlation <= 0.9]
    print("patients", len(d), "min correlation", d.correlation.min(), "median", d.correlation.median(), "at or below 0.9:", low.patient.tolist())
    if len(low):
        print(low.to_string(index=False))
        assert (low.best_correlation_after_shift < low.correlation).all(), "target and back-projection are misplaced for some patients"



def lr_at(step, steps, hi=1e-4, lo=1e-5):
    return lo + 0.5 * (hi - lo) * (1 + np.cos(np.pi * step / steps))


def crops(x, y, n, size, gen):
    """n random size x size patches per slice, the same for input and target."""
    b, _, h, w = x.shape
    i = torch.randint(0, h - size + 1, (b * n,), generator=gen)
    j = torch.randint(0, w - size + 1, (b * n,), generator=gen)
    idx = torch.arange(b).repeat_interleave(n)
    cut = lambda t: torch.stack([t[q, :, r : r + size, c : c + size] for q, r, c in zip(idx.tolist(), i.tolist(), j.tolist(), strict=True)])  # noqa: E731
    return cut(x), cut(y)


def train(a):
    ckpt, name = ckpt_dir(a.method), f"fold{a.fold}"
    ckpt.mkdir(parents=True, exist_ok=True)
    weights, resume = ckpt / f"{name}.pt", ckpt / f"{name}.resume.pt"
    if weights.exists():
        print("finished already:", weights, flush=True)
        return
    frame = frame_all()
    ids = frame.patient[frame.fold != a.fold].tolist()
    if a.limit:
        ids = ids[:: max(1, len(ids) // a.limit)][: a.limit]
    dev, gan, v2 = a.device, a.method.startswith("wganvgg"), a.method == "wganvgg_v2"
    torch.manual_seed(a.fold)
    gen = torch.Generator().manual_seed(a.fold)
    model = make(a.method).to(dev).to(memory_format=torch.channels_last)
    redraws = 0
    if v2 and not (ckpt / f"{name}.resume.pt").exists():
        
        
        
        
        probe = torch.cat([torch.rand(4, 1, 64, 64, generator=torch.Generator().manual_seed(0)), torch.full((1, 1, 64, 64), 1 / 3)]).to(dev)
        while (model(probe) > 0).float().mean() < 0.5:
            redraws += 1
            torch.manual_seed(a.fold + 1000 * redraws)
            model = make(a.method).to(dev).to(memory_format=torch.channels_last)
        print("initialisation drawn again", redraws, "times", flush=True)
    if gan:
        
        
        
        
        
        
        
        
        critic, vgg = WGANCritic().to(dev), Perceptual().to(dev)
        lr = 1e-5 if v2 else 1e-4
        opt = torch.optim.Adam(model.parameters(), lr, betas=(0.5, 0.9))
        opt_d = torch.optim.Adam(critic.parameters(), lr, betas=(0.5, 0.9))
        opt_pre = torch.optim.Adam(model.parameters(), 1e-4) if v2 else None
    else:
        opt = torch.optim.Adam(model.parameters(), 1e-4)
    first, curve = 0, []
    if resume.exists():
        r = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        gen.set_state(r["gen"].cpu())
        if gan:
            critic.load_state_dict(r["critic"])
            opt_d.load_state_dict(r["opt_d"])
            if v2:
                opt_pre.load_state_dict(r["opt_pre"])
        first, curve = r["step"], r["curve"]
        print("resumed", resume, "at step", first, flush=True)
    data = Slices(ids, a.steps * a.batch, a.fold)
    loader = DataLoader(data, a.batch, sampler=range(first * a.batch, a.steps * a.batch), num_workers=a.workers, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)  # fmt: skip
    print(a.method, name, "training patients", len(ids), "all-view only", sum(len(s.views) == 1 for s in data.patients),
          "parameters", sum(p.numel() for p in model.parameters()), flush=True)  # fmt: skip
    start, losses = time.time(), []
    model.train()
    for step, (x, y) in enumerate(loader, start=first):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        if gan and v2 and step < V2_PRE:  
            xp, yp = crops(x, y, 4, 64, gen)
            fake = model(xp)
            loss = F.mse_loss(fake, yp)
            opt_pre.zero_grad(set_to_none=True)
            loss.backward()
            opt_pre.step()
            losses.append((loss.item(), F.mse_loss(xp, yp).item(), float("nan"), float("nan")))
        elif gan:
            for _ in range(4):
                xp, yp = crops(x, y, 4, 64, gen)
                with torch.no_grad():
                    fake = model(xp)
                eps = torch.rand(len(yp), 1, 1, 1, device=dev)
                mix = (eps * yp + (1 - eps) * fake).requires_grad_(True)
                grad = torch.autograd.grad(critic(mix).sum(), mix, create_graph=True)[0]
                gp = ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()
                wd = critic(yp).mean() - critic(fake).mean()
                opt_d.zero_grad(set_to_none=True)
                (-wd + 10 * gp).backward()
                opt_d.step()
            xp, yp = crops(x, y, 4, 64, gen)
            fake = model(xp)
            perc = F.mse_loss(vgg(fake), vgg(yp))
            loss = -critic(fake).mean() + 0.1 * perc
            if not (v2 and step < V2_PRE + V2_CRITIC):  
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                losses.append((F.mse_loss(fake, yp).item(), F.mse_loss(xp, yp).item(), perc.item(), wd.item()))
        else:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.steps)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            loss = F.mse_loss(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append((loss.item(), F.mse_loss(x, y).item()))
        if not np.isfinite(losses[-1][0]):
            raise RuntimeError(f"loss is not finite at step {step + 1}")
        if step % 100 == 99 or step + 1 == a.steps:
            m = np.mean(losses[-100:], 0)
            
            curve.append([step + 1, *(float(np.sqrt(v) * 3072) for v in m[:2]), *map(float, m[2:])])
            print(a.method, name, step + 1, "rmse_hu", round(curve[-1][1], 2), "input_rmse_hu", round(curve[-1][2], 2),
                  *(round(v, 4) for v in curve[-1][3:]), "seconds", round(time.time() - start), flush=True)  # fmt: skip
        if (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "step": step + 1, "curve": curve}
            if gan:
                state |= {"critic": critic.state_dict(), "opt_d": opt_d.state_dict()}
            if v2:
                state["opt_pre"] = opt_pre.state_dict()
            torch.save(state, resume.with_suffix(".tmp"))
            resume.with_suffix(".tmp").replace(resume)
    (ckpt / f"{name}.json").write_text(json.dumps({
        "method": a.method, "fold": a.fold, "steps": a.steps, "batch": a.batch, "train_patients": len(ids),
        "all_view_only_patients": sum(len(s.views) == 1 for s in data.patients), "seconds_last_session": time.time() - start,
        "parameters": sum(p.numel() for p in model.parameters()),
        "curve_columns": ["step", "rmse_hu", "input_rmse_hu"] + (["perceptual", "wasserstein"] if gan else []), "curve": [[None if isinstance(v, float) and np.isnan(v) else v for v in c] for c in curve]}
        | ({"mse_only_steps": V2_PRE, "critic_only_steps": V2_CRITIC, "learning_rate": 1e-5} if v2 else {}), indent=1) + "\n")  # fmt: skip
    torch.save(model.state_dict(), weights.with_suffix(".tmp"))
    weights.with_suffix(".tmp").replace(weights)
    resume.unlink(missing_ok=True)
    print("wrote", weights, flush=True)



def restore(net, vol, chunk=32):
    """Network applied to every slice of a volume (slices, 256, 256) in HU; returns HU."""
    out = []
    for i in range(0, len(vol), chunk):
        x = scale(vol[i : i + chunk])[:, None].contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(x)
        out.append(unscale(y.float()[:, 0]))
    return torch.cat(out)


def fold_patients(fold):
    ref = np.load(ROOT / "results" / REF / f"fold{fold}.npz", allow_pickle=True)
    P = ref["patient"].astype(str)
    return ref, P, [p for p in dict.fromkeys(P.tolist()) if p not in base.EXCLUDED]


@torch.inference_mode()
def evaluate(a):
    import raw_backproject as bp
    import raw_encoder_stress as st
    import train_raw_encoder as v1
    from ct_pilot import load_model

    methods = ["none"] + [m for m in a.methods if m != "none"]
    ref, P, ids = fold_patients(a.fold)
    ids = ids[a.part :: a.parts]
    if a.limit:
        ids = ids[: a.limit]
    path = lambda m, p: out_dir() / m / "patients" / f"{p}.npz"  # noqa: E731
    todo = [p for p in ids if not all(path(m, p).exists() for m in methods)]
    print("fold", a.fold, "part", a.part, "patients", len(ids), "to do", len(todo), "methods", methods, flush=True)
    if not todo:
        return
    dev = a.device
    teacher = load_model(dev).requires_grad_(False).eval()
    nets = {}
    for m in methods[1:]:
        nets[m] = make(m).to(dev).to(memory_format=torch.channels_last).eval()
        nets[m].load_state_dict(torch.load(ckpt_dir(m) / f"fold{a.fold}.pt", map_location=dev, weights_only=True))
    for p in todo:
        t0 = time.time()
        need = [m for m in methods if not path(m, p).exists()]
        sel = P == p
        z0s = ref["z0"][sel]
        res = {m: {"z0": z0s, "image_full": ref["image_full"][sel]} for m in need}
        geo = bp.Geometry(p)
        keep = bp.valid_slices(geo)
        z = geo.image_z[keep]
        
        scanner = torch.from_numpy(np.load(bp.FULL / p / "full_dose_images.npy", mmap_mode="r")[keep].astype(np.float32))
        blank = (F.avg_pool2d(scanner[:, None], 512 // bp.SIZE)[:, 0] < -1500).to(dev)
        full = np.load(bp.PAIR / p / "full_dose_projections.npy").astype(np.float32)
        low = np.load(bp.PAIR / p / "low_dose_projections.npy").astype(np.float32)
        for kind, value in st.CONDITIONS:
            if kind == "dose":
                s = 0.0 if value == 1 else st.noise_scale(p, value)
                g, data = geo, full + s * (low - full) if s else full
            else:
                g, data = st.sparse(geo, value), np.ascontiguousarray(full[::value])
            plain = st.volume(g, data, z, dev).masked_fill(blank, -1024)
            for m in need:
                vol = plain if m == "none" else restore(nets[m], plain).masked_fill(blank, -1024)
                res[m][f"{m}_{st.label(kind, value)}"] = np.stack([v1.teach(teacher, st.slab(vol, z, z0))[0].float().cpu().numpy()[0] for z0 in z0s])
        for m in need:
            f = path(m, p)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f.with_suffix(".tmp.npz"), **res[m])
            f.with_suffix(".tmp.npz").replace(f)
        print(a.fold, p, geo.vendor, len(z0s), "seconds", round(time.time() - t0), flush=True)



def summarise(a):
    import raw_encoder_stress as st
    from benchmark_classical_filters import boot_weights, r2_from, stats  
    from compare_fold0 import vendor

    conds = [st.label(k, v) for k, v in st.CONDITIONS]
    frame = frame_all()
    done = {m: {f.stem for f in (out_dir() / m / "patients").glob("*.npz") if not f.name.endswith(".tmp.npz")} for m in ["none"] + METHODS}
    methods = [m for m in ["none"] + METHODS if done[m]]
    ids = [p for p in frame.patient if all(p in done[m] for m in methods)]
    print("methods", {m: len(done[m]) for m in methods}, "patients with every method", len(ids), "of", len(frame), flush=True)
    if a.require_all and len(ids) < len(frame):
        raise SystemExit("not every patient is evaluated yet")
    data = {m: {p: dict(np.load(out_dir() / m / "patients" / f"{p}.npz")) for p in ids} for m in methods}
    
    
    
    assert bool(a.reference) == bool(a.image_route) == bool(a.suffix)
    ref_model, image_model, atol = a.reference or REF, a.image_route or IMAGE_ROUTE, 0.1 if a.reference else 1e-5
    ours = {p: dict(np.load(ROOT / "results" / f"{ref_model}_stress" / "patients" / f"{p}.npz")) for p in ids}
    image = {p: dict(np.load(ROOT / "results" / f"{image_model}_stress" / "patients" / f"{p}.npz")) for p in ids}
    for p in ids:
        t = ours[p]["image_full"]
        assert np.allclose(image[p]["z0"], ours[p]["z0"]) and np.allclose(image[p]["image_full"], t, atol=atol), p
        for m in methods:
            assert np.allclose(data[m][p]["z0"], ours[p]["z0"]) and np.allclose(data[m][p]["image_full"], t, atol=atol), (m, p)
    V = {p: vendor(p) for p in ids}
    groups = {"chest": lambda p: p[0] == "C", "abdomen": lambda p: p[0] == "L",
              "chest GE": lambda p: p[0] == "C" and V[p] == "GE", "chest Siemens": lambda p: p[0] == "C" and V[p] == "SI",
              "abdomen GE": lambda p: p[0] == "L" and V[p] == "GE", "abdomen Siemens": lambda p: p[0] == "L" and V[p] == "SI",
              "GE": lambda p: V[p] == "GE", "Siemens": lambda p: V[p] == "SI"}  # fmt: skip
    rng = np.random.default_rng(20261126)
    q = lambda b: (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)))  # noqa: E731
    rows, checks = [], []
    for g, inside in groups.items():
        who = [p for p in ids if inside(p)]
        if len(who) < 2:
            continue
        W, one = boot_weights(len(who), rng, BOOT), np.ones((1, len(who)))
        for cond in conds:
            T = [ours[p]["image_full"] for p in who]
            refs = {}
            for label, src in (("measurement route", ours), ("equal-training image route", image), ("stored reconstruct-then-encode", None)):
                S = [stats((ours if src is None else src)[p][("plain_" if src is None else "raw_") + cond], t) for p, t in zip(who, T, strict=True)]
                refs[label] = (r2_from(S, one)[0], r2_from(S, W))
                lo, hi = q(refs[label][1])
                rows.append({"group": g, "patients": len(who), "condition": cond, "method": label, "r2": refs[label][0], "r2_low": lo, "r2_high": hi})
            eo, bo = refs["measurement route"]
            ei, bi = refs["equal-training image route"]
            for m in methods:
                S = [stats(data[m][p][f"{m}_{cond}"], t) for p, t in zip(who, T, strict=True)]
                e, b = r2_from(S, one)[0], r2_from(S, W)
                (lo, hi), (dl, dh), (il, ih) = q(b), q(bo - b), q(bi - b)
                rows.append({"group": g, "patients": len(who), "condition": cond, "method": m, "r2": e, "r2_low": lo, "r2_high": hi,
                             "measurement_minus_method": eo - e, "measurement_minus_method_low": dl, "measurement_minus_method_high": dh,
                             "image_route_minus_method": ei - e, "image_route_minus_method_low": il, "image_route_minus_method_high": ih})  # fmt: skip
                if m == "none":  
                    gap = max(float(np.abs(data[m][p][f"none_{cond}"] - ours[p][f"plain_{cond}"]).max()) for p in who)
                    checks.append({"group": g, "patients": len(who), "condition": cond, "none": e, "stored_reconstruct_then_encode":
                                   refs["stored reconstruct-then-encode"][0], "largest_embedding_difference": gap})  # fmt: skip
    out = pd.DataFrame(rows)
    out.to_csv(out_dir() / f"summary{a.suffix}.csv", index=False)
    pd.DataFrame(checks).to_csv(out_dir() / f"check_none_vs_stored{a.suffix}.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.pivot_table(index=["group", "condition"], columns="method", values="r2", sort=False).round(3).to_string())
    print(pd.DataFrame(checks).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "train", "eval", "summarise"])
    ap.add_argument("--method", choices=METHODS, default="redcnn")
    ap.add_argument("--methods", nargs="+", default=METHODS, help="eval: networks to apply (needs their fold checkpoints)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="use this many patients only (smoke test)")
    ap.add_argument("--tag", default="", help="suffix of the output folders (e.g. smoke)")
    ap.add_argument("--require-all", action="store_true", help="summarise: fail unless every patient is evaluated")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reference", default="", help="summarise: measurement-route model of the reference rows (default raw_encoder_v10)")
    ap.add_argument("--image-route", default="", help="summarise: equal-training image-route model (default plain_encoder_v10)")
    ap.add_argument("--suffix", default="", help="summarise: with --reference and --image-route, suffix of the output files (e.g. _v11)")
    args = ap.parse_args()
    if args.tag:
        NAME = f"{NAME}_{args.tag}"
    {"check": check, "train": train, "eval": evaluate, "summarise": summarise}[args.mode](args)
