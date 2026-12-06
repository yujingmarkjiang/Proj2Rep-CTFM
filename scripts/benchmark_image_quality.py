'Image quality of the learned restoration networks on held-out patients, independent of the foundation model.'

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_learned_restoration as bl  # noqa: E402
from benchmark_classical_filters import APPLY  # noqa: E402

OUT = bl.ROOT / "results" / "benchmark_learned"
FILTERS = [f for f in APPLY if f != "none"]
METRICS = ["rmse_body", "rmse_all", "psnr", "ssim"]
BOOT = 2000


def gauss_window(device, size=11, sigma=1.5):
    g = torch.exp(-0.5 * ((torch.arange(size, device=device, dtype=torch.float64) - size // 2) / sigma) ** 2)
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_slices(x, y, k1=0.01, k2=0.03, chunk=64):
    """SSIM of every slice; x, y (slices, H, W) in [0, 1] (dynamic range 1). Double precision."""
    w = gauss_window(x.device)
    c1, c2 = k1**2, k2**2
    out = []
    for i in range(0, len(x), chunk):
        a, b = x[i : i + chunk, None].double(), y[i : i + chunk, None].double()
        ma, mb = F.conv2d(a, w), F.conv2d(b, w)
        va, vb, cab = F.conv2d(a * a, w) - ma * ma, F.conv2d(b * b, w) - mb * mb, F.conv2d(a * b, w) - ma * mb
        s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
        out.append(s.mean((1, 2, 3)))
    return torch.cat(out)


def metrics(vol, ref, blank):
    """vol, ref (slices, 256, 256) in HU, already air where blank."""
    v, r = vol.clamp(-1024, 2048).double(), ref.clamp(-1024, 2048).double()
    se, data = (v - r) ** 2, ~blank
    body = data & (ref > -500)
    mse = float(se[data].mean())
    return {"rmse_body": float(se[body].mean().sqrt()), "rmse_all": mse**0.5, "psnr": float(10 * np.log10(3072.0**2 / mse)),
            "ssim": float(ssim_slices(bl.scale(vol), bl.scale(ref)).mean()), "mean_error_body": float((v - r)[body].mean())}  # fmt: skip


@torch.inference_mode()
def run(a):
    dev = a.device
    frame = bl.frame_all()
    ids = frame.patient[frame.fold == a.fold].tolist()
    if a.limit:
        ids = ids[: a.limit]
    learned = [m for m in a.methods if (bl.ckpt_dir(m) / f"fold{a.fold}.pt").exists()]
    methods = ["none"] + (FILTERS if a.filters else []) + learned
    path = lambda m, p: OUT / "image_quality" / m / f"{p}.csv"  # noqa: E731
    nets = {}
    for m in learned:
        nets[m] = bl.make(m).to(dev).to(memory_format=torch.channels_last).eval()
        nets[m].load_state_dict(torch.load(bl.ckpt_dir(m) / f"fold{a.fold}.pt", map_location=dev, weights_only=True))
    print("fold", a.fold, "patients", len(ids), "methods", methods, flush=True)
    for p in ids:
        need = [m for m in methods if not path(m, p).exists()]
        if not need:
            continue
        s = bl.Patient(p)
        y = torch.from_numpy(np.ascontiguousarray(s.scanner()[s.match]).astype(np.float32)).to(dev)
        ref = F.avg_pool2d(y[:, None], y.shape[-1] // 256)[:, 0]
        blank = ref < -1500
        ref = ref.masked_fill(blank, -1024)
        rows = {m: [] for m in need}
        for level in ("full", "low"):
            for k in bl.VIEWS:
                f = s.dir / f"bank_pl_{level}_v{k}.npy"
                if not f.exists():
                    continue
                plain = torch.from_numpy(np.load(f).astype(np.float32)).to(dev).masked_fill(blank, -1024)
                assert plain.shape == ref.shape, (p, plain.shape, ref.shape)
                for m in need:
                    if m == "none":
                        vol = plain
                    elif m in nets:
                        vol = bl.restore(nets[m], plain).masked_fill(blank, -1024)
                    else:
                        vol = APPLY[m](plain).masked_fill(blank, -1024)
                    rows[m].append({"patient": p, "fold": a.fold, "level": level, "views": k, "method": m, "slices": len(ref),
                                    **metrics(vol, ref, blank)})  # fmt: skip
        for m in need:
            path(m, p).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows[m]).to_csv(path(m, p).with_suffix(".tmp"), index=False)
            path(m, p).with_suffix(".tmp").replace(path(m, p))
        print(a.fold, p, len(ref), flush=True)


def summarise(a):
    from compare_fold0 import vendor

    files = sorted((OUT / "image_quality").glob("*/*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(OUT / "image_quality_patients.csv", index=False)
    frame = bl.frame_all()
    V = {p: vendor(p) for p in frame.patient}
    d["region"] = np.where(d.patient.str[0] == "C", "chest", "abdomen")
    d["vendor"] = d.patient.map(V).map({"GE": "GE", "SI": "Siemens"})
    methods = ["none"] + [m for m in d.method.unique() if m != "none"]
    groups = {"chest": d.region == "chest", "abdomen": d.region == "abdomen"}
    for r in ("chest", "abdomen"):
        for v in ("GE", "Siemens"):
            groups[f"{r} {v}"] = (d.region == r) & (d.vendor == v)
    rng = np.random.default_rng(20261126)
    q = lambda b: (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)))  # noqa: E731
    rows = []
    for g, sel in groups.items():
        for (level, k), c in d[sel].groupby(["level", "views"], sort=False):
            wide = c.pivot(index="patient", columns="method", values=METRICS)
            wide = wide[wide[("ssim", "none")].notna()]
            dose = "routine" if level == "full" else ("10%" if g.startswith("chest") else "25%")
            n = len(wide)
            if n < 2:
                continue
            idx = rng.integers(n, size=(BOOT, n))  
            for m in methods:
                if ("ssim", m) not in wide or wide[("ssim", m)].isna().any():
                    continue  
                row = {"group": g, "dose": dose, "level": level, "views": f"1/{k}", "patients": n, "method": m}
                for met in METRICS:
                    x, x0 = wide[(met, m)].to_numpy(), wide[(met, "none")].to_numpy()
                    lo, hi = q(x[idx].mean(1))
                    dl, dh = q((x - x0)[idx].mean(1))
                    row |= {met: x.mean(), f"{met}_low": lo, f"{met}_high": hi, f"{met}_minus_none": (x - x0).mean(),
                            f"{met}_minus_none_low": dl, f"{met}_minus_none_high": dh}  # fmt: skip
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "image_quality.csv", index=False)
    pd.set_option("display.width", 250)
    show = out[out.group.isin(["chest", "abdomen"]) & (out.views == "1/1")]
    print(show[["group", "dose", "patients", "method", *METRICS, "rmse_body_minus_none_low", "rmse_body_minus_none_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "summarise"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=bl.METHODS)
    ap.add_argument("--filters", action="store_true", help="also the classical filters")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    {"run": run, "summarise": summarise}[args.mode](args)
