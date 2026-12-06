'Same network, same patients, same labels: detector measurements or images.'

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/processed/ctpd_full_v1"
PAIR = ROOT / "data/processed/ctpd_pairs_v1"
OUT = ROOT / "results/raw_vs_image_v1"
LOW = ROOT / "results/raw_vs_image_lowtrain_v1"  
HALF = 18.0  
NEAR, FAR = 12.0, 24.0  
STEP = 12.0  
SHAPE = {"image": (24, 512, 512), "projection": (288, 64, 736)}
STRIDES = {
    "image": [(1, 2, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)],
    "projection": [(2, 1, 2), (2, 1, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)],
}
SEED = 20261119


EXCLUDED = {"L035"}


def patients(low_only=False, body="C"):
    'Patients with routine-dose images and projections (optionally also low-dose images), with folds.'
    lesions = pd.read_csv(PAIR / "lesions.csv")
    rows = []
    for p in sorted(x.parent.name for x in PAIR.glob(f"{body}*/full_dose_projections.json")):
        if low_only and not (FULL / p / "low_dose_images.json").exists():
            continue
        m = json.loads((FULL / p / "full_dose_projections.json").read_text())
        low = PAIR / p / "low_dose_projections.json"
        if body != "C" and (not low.exists() or json.loads(low.read_text())["shape"]
                            != json.loads((PAIR / p / "full_dose_projections.json").read_text())["shape"]):
            continue  
        rows.append({"patient": p, "siemens": int(m["manufacturer"].upper().startswith("SIEMENS")),
                     "female": int(m["sex"] == "F"), "nodule": int(p in set(lesions.patient))})  # fmt: skip
    d = pd.DataFrame(rows)
    strata = d.siemens * 4 + d.female * 2 + d.nodule
    d["fold"] = -1
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, strata)):
        d.loc[te, "fold"] = f
    
    
    
    d = d[~d.patient.isin(EXCLUDED)].reset_index(drop=True)
    return d, lesions




LOMO = {10: "SIEMENS", 11: "GE"}


def split(frame, fold):
    '`frame` with its `fold` column set so that frame.fold != fold is the training set and == fold the test set.'
    if fold not in LOMO:
        return frame
    frame = frame.copy()
    frame["fold"] = np.where(frame.siemens == int(LOMO[fold] == "SIEMENS"), -1, fold)
    tr, te = frame[frame.fold != fold], frame[frame.fold == fold]
    assert len(tr) and len(te) and len(tr) + len(te) == len(frame)
    assert not set(tr.siemens) & set(te.siemens), "training and test manufacturers overlap"
    assert not set(tr.patient) & set(te.patient), "training and test patients overlap"
    count = lambda d: f"{len(d)} patients ({(d.patient.str[0] == 'C').sum()} chest, {(d.patient.str[0] == 'L').sum()} abdomen)"  # noqa: E731
    print(f"leave one manufacturer out, fold id {fold}: train {LOMO[fold]} {count(tr)}; "
          f"test {'GE' if LOMO[fold] == 'SIEMENS' else 'SIEMENS'} {count(te)}", flush=True)  # fmt: skip
    return frame


class Scan:
    def __init__(self, patient, arm, dose):
        self.patient = patient
        if arm == "image":
            m = json.loads((FULL / patient / f"{dose}_dose_images.json").read_text())
            self.x = np.load(FULL / patient / f"{dose}_dose_images.npy", mmap_mode="r")
            if dose == "low":  
                full = json.loads((FULL / patient / "full_dose_images.json").read_text())
                if not np.allclose(m["z_mm"], full["z_mm"], atol=0.01):
                    raise ValueError(f"{patient}: low-dose slices differ from routine-dose slices")
            self.z = np.array(m["z_mm"])
        else:
            m = json.loads((PAIR / patient / f"{dose}_dose_projections.json").read_text())
            self.x = np.load(PAIR / patient / f"{dose}_dose_projections.npy", mmap_mode="r")
            g = np.load(PAIR / patient / f"{dose}_dose_projections.npz")
            self.z, self.angle = g["z_mm"], g["angle_rad"]
            self.n = round(m["groups_per_rotation"])
        
        
        ref = json.loads((FULL / patient / "full_dose_images.json").read_text())["z_mm"]
        g = np.load(PAIR / patient / "full_dose_projections.npz")["z_mm"]
        self.lo = max(min(ref) + HALF, g.min() + HALF)
        self.hi = min(max(ref) - HALF, g.max() - HALF)

    def slab(self, arm, z0, mirror=False):
        if arm == "image":
            keep = np.flatnonzero(np.abs(self.z - z0) <= HALF)
            x = torch.from_numpy(np.ascontiguousarray(self.x[keep[0] : keep[-1] + 1])).float()
            x = (x.clamp(-1024, 600) + 400) / 500
            if mirror:
                x = x.flip(2)
        else:
            c = int(np.abs(self.z - z0).argmin())
            a = min(max(c - self.n // 2, 0), len(self.z) - self.n)
            order = np.argsort(np.mod(self.angle[a : a + self.n], 2 * np.pi))
            x = torch.from_numpy(np.ascontiguousarray(self.x[a : a + self.n])[order]).float()
            x = x / 4 - 0.5
            if mirror:  
                x = x.flip(2).flip(0)
        if tuple(x.shape) != SHAPE[arm]:
            x = F.interpolate(x[None, None], SHAPE[arm], mode="trilinear", align_corners=False)[0, 0]
        return x[None]


class Slabs(Dataset):
    def __init__(self, arm, scans, table, train):
        self.arm, self.scans, self.table, self.train = arm, scans, table.reset_index(drop=True), train

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        r = self.table.iloc[i]
        return self.scans[r.patient].slab(self.arm, r.z0, bool(r.mirror)), np.float32(r.y), i


def grid(scans, frame, lesions, target):
    """Fixed evaluation slabs."""
    rows = []
    for p in frame.itertuples():
        s = scans[p.patient]
        lz = lesions.z_mm[lesions.patient == p.patient].to_numpy()
        for z0 in np.arange(s.lo, s.hi + 1e-6, STEP):
            gap = np.abs(lz - z0).min() if len(lz) else np.inf
            y = p.female if target == "sex" else (1.0 if gap <= NEAR else 0.0 if gap > FAR else np.nan)
            rows.append({"patient": p.patient, "z0": z0, "y": y, "mirror": 0})
    return pd.DataFrame(rows)


def draw(scans, frame, lesions, target, n, rng):
    """Random training slabs: for nodules, half centred within NEAR of a marked nodule."""
    rows = []
    mine = lesions[lesions.patient.isin(frame.patient)]
    while len(rows) < n:
        if target == "nodule" and len(rows) % 2 == 0:
            r = mine.iloc[rng.integers(len(mine))]
            s = scans[r.patient]
            z0 = float(np.clip(r.z_mm + rng.uniform(-NEAR, NEAR), s.lo, s.hi))
            if abs(z0 - r.z_mm) > NEAR:
                continue
            rows.append({"patient": r.patient, "z0": z0, "y": 1.0, "mirror": rng.integers(2)})
            continue
        p = frame.iloc[rng.integers(len(frame))]
        s = scans[p.patient]
        z0 = rng.uniform(s.lo, s.hi)
        lz = lesions.z_mm[lesions.patient == p.patient].to_numpy()
        if target == "nodule" and len(lz) and np.abs(lz - z0).min() <= FAR:
            continue
        rows.append({"patient": p.patient, "z0": z0, "y": float(p.female) if target == "sex" else 0.0,
                     "mirror": rng.integers(2)})  # fmt: skip
    return pd.DataFrame(rows)


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.c1 = nn.Conv3d(a, b, 3, stride, 1, bias=False)
        self.n1 = nn.BatchNorm3d(b)
        self.c2 = nn.Conv3d(b, b, 3, 1, 1, bias=False)
        self.n2 = nn.BatchNorm3d(b)
        self.skip = nn.Sequential(nn.Conv3d(a, b, 1, stride, bias=False), nn.BatchNorm3d(b))

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)), inplace=True)
        return F.relu(self.n2(self.c2(y)) + self.skip(x), inplace=True)


class Net(nn.Module):
    def __init__(self, strides, width=(24, 48, 96, 192, 384)):
        super().__init__()
        layers, a = [], 1
        for b, s in zip(width, strides, strict=True):
            layers += [Block(a, b, s), Block(b, b, 1)] if a > 1 else [Block(a, b, s)]
            a = b
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * a, 1)

    def forward(self, x):
        h = self.body(x)
        return self.head(torch.cat([h.amax((2, 3, 4)), h.mean((2, 3, 4))], 1)).squeeze(1)


@torch.inference_mode()
def score(model, arm, scans, table, device, workers):
    model.eval()
    out = np.zeros(len(table), np.float32)
    for x, _, i in DataLoader(Slabs(arm, scans, table, False), 16, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i.numpy()] = model(x.to(device)).float().cpu().numpy()
    return out


def run(a):
    low = a.train_dose == "low"
    out = (LOW if low else OUT) / a.target / a.arm
    out.mkdir(parents=True, exist_ok=True)
    name = f"seed{a.seed}_fold{a.fold}"
    weights = ROOT / "checkpoints" / out.parents[1].name / a.target / a.arm / f"{name}.pt"
    frame, lesions = patients(low)
    train, test = frame[frame.fold != a.fold], frame[frame.fold == a.fold]
    model = Net(STRIDES[a.arm]).to(a.device).to(memory_format=torch.channels_last_3d)
    if weights.exists():
        model.load_state_dict(torch.load(weights, map_location=a.device, weights_only=True))
    else:
        torch.manual_seed(a.seed * 10 + a.fold)
        rng = np.random.default_rng(a.seed * 10 + a.fold)
        scans = {p: Scan(p, a.arm, a.train_dose) for p in train.patient}
        table = draw(scans, train, lesions, a.target, a.steps * a.batch, rng)
        loader = DataLoader(Slabs(a.arm, scans, table, True), a.batch, num_workers=a.workers, drop_last=True)
        opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.05)
        start, losses = time.time(), []
        model.train()
        for step, (x, y, _) in enumerate(loader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x.to(a.device, non_blocking=True))
            loss = F.binary_cross_entropy_with_logits(logit.float(), y.to(a.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step % 100 == 99:
                print(a.target, a.arm, a.seed, a.fold, step + 1, round(float(np.mean(losses[-100:])), 4),
                      round(time.time() - start), flush=True)  # fmt: skip
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights)
        (out / f"{name}.json").write_text(json.dumps({
            "steps": a.steps, "batch": a.batch, "final_loss": float(np.mean(losses[-100:])),
            "seconds": time.time() - start, "train_patients": len(train), "test_patients": len(test),
            "parameters": sum(p.numel() for p in model.parameters())}, indent=2) + "\n")  # fmt: skip
    for dose in ("full", "low"):
        ready = FULL / "{}" / f"{dose}_dose_images.json" if a.arm == "image" else PAIR / "{}" / f"{dose}_dose_projections.json"
        have = [p for p in test.patient if Path(str(ready).format(p)).exists()]
        path = out / f"{name}_{dose}.csv"
        if not have or (path.exists() and pd.read_csv(path).patient.nunique() == len(have)):
            continue
        held = {p: Scan(p, a.arm, dose) for p in have}
        t = grid(held, test[test.patient.isin(have)], lesions, a.target)
        t["score"] = score(model, a.arm, held, t, a.device, a.workers)
        t.drop(columns="mirror").to_csv(path, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=list(SHAPE), required=True)
    p.add_argument("--target", choices=["nodule", "sex"], required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--train-dose", choices=["full", "low"], default="full")
    run(p.parse_args())
