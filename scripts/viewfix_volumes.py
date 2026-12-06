'Thinned-view bank volumes by group (fold 0 held-out): how they differ from all views (2026-11-27 diagnostic).'

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_backproject as bp  # noqa: E402
from compare_fold0 import ROOT, vendor  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "dn3_"
ref = np.load(ROOT / "results/raw_encoder_v10/fold0.npz", allow_pickle=True)
ids = sorted(set(ref["patient"].astype(str)) - {"L035"})
rows = {}
for p in ids:
    g = ("chest " if p[0] == "C" else "abd ") + vendor(p)
    geo = bp.Geometry(p)
    keep = bp.valid_slices(geo)
    sl = np.linspace(len(keep) * 0.15, len(keep) * 0.85, 12).astype(int)
    img = torch.from_numpy(np.load(bp.FULL / p / "full_dose_images.npy", mmap_mode="r")[keep[sl]].astype(np.float32))
    img = F.avg_pool2d(img[:, None], 2)[:, 0]
    body = -F.max_pool2d(-(img > -500).float()[:, None], 9, 1, 4)[:, 0] > 0.5
    v = {}
    for k in (1, 2, 4, 8):
        f = bp.OUT / p / f"bank_{tag}0_full_v{k}.npy"
        if f.exists():
            v[k] = torch.from_numpy(np.load(f, mmap_mode="r")[sl].astype(np.float32))
    hp = lambda x: x - F.avg_pool2d(x[:, None], 3, 1, 1)[:, 0]  # noqa: E731
    r = {"hp1": hp(v[1])[body].pow(2).mean().sqrt().item(), "vs_scanner_rms": (v[1].clamp(-1024, 3000) - img)[body].pow(2).mean().sqrt().item(),
         "scanner_hp": hp(img)[body].pow(2).mean().sqrt().item()}  # fmt: skip
    fy = torch.fft.fftfreq(256)[:, None]
    fx = torch.fft.fftfreq(256)[None]
    high = (fy**2 + fx**2).sqrt() > 0.25
    for k in (2, 4, 8):
        if k not in v:
            continue
        d = (v[k] - v[1]) * body
        s = torch.fft.fft2(d).abs() ** 2
        r[f"bias{k}"] = d[body].mean().item()
        r[f"rms{k}"] = d[body].pow(2).mean().sqrt().item()
        r[f"high{k}"] = (s[:, high].sum() / s.sum()).item()
        r[f"hp{k}"] = hp(v[k])[body].pow(2).mean().sqrt().item()
    rows.setdefault(g, []).append(r)
    print(p, g, {a: round(b, 2) for a, b in r.items()}, flush=True)
print(f"\nbank tag {tag}: group medians")
for g, rs in rows.items():
    keys = sorted({a for r in rs for a in r})
    print(f"{g:9s} n={len(rs):2d} " + "  ".join(f"{a} {np.median([r[a] for r in rs if a in r]):.2f}" for a in keys))
