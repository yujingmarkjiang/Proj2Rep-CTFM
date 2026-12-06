'Non-learned image-domain smoothing as a comparator of the measurement route.'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_backproject as bp  # noqa: E402
import train_raw_encoder as v1  # noqa: E402
import train_raw_encoder_v2 as v2  # noqa: E402
import train_raw_vs_image as base  # noqa: E402
from compare_fold0 import vendor  # noqa: E402

ROOT = base.ROOT
MODEL = "raw_encoder_v10"
OUT = ROOT / "results" / "benchmark_classical"
CONDITIONS = {"dose_1": ("full", 1), "supplied_low": ("low", 1), "views_2": ("full", 2), "views_4": ("full", 4), "views_8": ("full", 8)}
FILTERS = ["none", "gauss1", "gauss2", "median3", "bilateral150", "bilateral400", "tv0.1", "tv0.3"]
SUPPLIED = {"C": "dose_0.1", "L": "dose_0.25"}
BOOT = 1000



def _gauss1d(x, sigma, dim):
    r = max(1, int(np.ceil(4 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    shape = [1, 1, 1, 1, 1]
    shape[dim + 2] = -1
    pad = [0, 0, 0, 0, 0, 0]
    pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r
    return F.conv3d(F.pad(x[None, None], pad, mode="replicate"), k.view(shape))[0, 0]


def gaussian(x, sigma_xy, sigma_z=0.5):
    for dim, s in ((0, sigma_z), (1, sigma_xy), (2, sigma_xy)):
        x = _gauss1d(x, s, dim)
    return x


def median3(x, chunk=32):
    p = F.pad(x[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    out = []
    for i in range(0, x.shape[0], chunk):
        w = p[i : i + min(chunk, x.shape[0] - i) + 2].unfold(0, 3, 1).unfold(1, 3, 1).unfold(2, 3, 1)
        out.append(w.reshape(*w.shape[:3], 27).median(-1).values)
    return torch.cat(out)


def bilateral(x, sigma_s=2.0, sigma_r=100.0, radius=3):
    p = F.pad(x[:, None], (radius,) * 4, mode="replicate")[:, 0]
    num, den = torch.zeros_like(x), torch.zeros_like(x)
    h, w = x.shape[1:]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            q = p[:, radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            wgt = torch.exp(-0.5 * ((q - x) / sigma_r) ** 2 - 0.5 * (dy * dy + dx * dx) / sigma_s**2)
            num += wgt * q
            den += wgt
    return num / den


def tv_chambolle(x, weight=0.1, eps=2e-4, max_iter=200):
    "In-plane total-variation denoising of every slice (Chambolle 2004; the algorithm of scikit-image's"
    x = x / 1000.0
    p = torch.zeros((2, *x.shape), device=x.device, dtype=x.dtype)
    g = torch.zeros_like(p)
    d = torch.zeros_like(x)
    out, e_init, e_prev = x, None, None
    for i in range(max_iter):
        if i > 0:
            d = -p.sum(0)
            d[:, 1:, :] += p[0, :, :-1, :]
            d[:, :, 1:] += p[1, :, :, :-1]
            out = x + d
        e = (d**2).sum()
        g[0, :, :-1, :] = out[:, 1:, :] - out[:, :-1, :]
        g[1, :, :, :-1] = out[:, :, 1:] - out[:, :, :-1]
        norm = (g**2).sum(0).sqrt()
        e = float((e + weight * norm.sum()) / x.numel())
        tau = 0.25
        p = (p - tau * g) / (norm * tau / weight + 1)[None]
        if i == 0:
            e_init = e_prev = e
        else:
            if abs(e_prev - e) < eps * e_init:
                break
            e_prev = e
    return out * 1000.0


APPLY = {"none": lambda x: x, "gauss1": lambda x: gaussian(x, 1.0), "gauss2": lambda x: gaussian(x, 2.0), "median3": median3,
         "bilateral150": lambda x: bilateral(x, sigma_r=150.0), "bilateral400": lambda x: bilateral(x, sigma_r=400.0),
         "tv0.1": lambda x: tv_chambolle(x, 0.1), "tv0.3": lambda x: tv_chambolle(x, 0.3)}  # fmt: skip



class Filtered(v2.Bank):
    'A Bank (train=False) whose routine-dose, all-view volume is a filtered volume held in memory, so that'

    def __init__(self, patient, tag, volume):
        super().__init__(patient, tag, False)
        self.files["full", 1] = volume


def blank_mask(patient, z, device):
    """Where the scanner image has no data (GE blanks the corners) the plain route is blanked too (as in the stress test)."""
    m = json.loads((base.FULL / patient / "full_dose_images.json").read_text())
    iz = np.array(m["z_mm"])
    keep = np.flatnonzero((iz >= z.min() - 1e-3) & (iz <= z.max() + 1e-3))
    assert len(keep) == len(z) and np.allclose(iz[keep], z, atol=1e-2), patient
    scanner = torch.from_numpy(np.load(base.FULL / patient / "full_dose_images.npy", mmap_mode="r")[keep].astype(np.float32))
    return (F.avg_pool2d(scanner[:, None], scanner.shape[-1] // 256)[:, 0] < -1500).to(device)


def fold_patients(fold):
    ref = np.load(ROOT / "results" / MODEL / f"fold{fold}.npz", allow_pickle=True)
    P = ref["patient"].astype(str)
    return ref, [p for p in dict.fromkeys(P.tolist()) if p not in base.EXCLUDED]


def assemble(fold):
    ref, ids = fold_patients(fold)
    files = [OUT / "patients" / f"{p}.npz" for p in ids]
    if not all(f.exists() for f in files):
        return False
    D = [np.load(f) for f in files]
    res = {"patient": np.concatenate([np.full(len(d["z0"]), p) for p, d in zip(ids, D, strict=True)])}
    for k in D[0].files:
        res[k] = np.concatenate([d[k] for d in D])
    path = OUT / f"fold{fold}.npz"
    np.savez_compressed(path.with_suffix(".tmp.npz"), **res)
    path.with_suffix(".tmp.npz").replace(path)
    print("wrote", path, len(res["patient"]), "slabs", flush=True)
    return True


@torch.inference_mode()
def run(a):
    from ct_pilot import load_model

    (OUT / "patients").mkdir(parents=True, exist_ok=True)
    ref, ids = fold_patients(a.fold)
    P = ref["patient"].astype(str)
    todo = [p for p in ids[a.part :: a.parts] if not (OUT / "patients" / f"{p}.npz").exists()]
    if todo:
        dev = a.device
        teacher = load_model(dev).requires_grad_(False).eval()
        for p in todo:
            m = P == p
            z0s = ref["z0"][m]
            res = {"z0": z0s, "image_full": ref["image_full"][m]}
            z = np.array(json.loads((v2.BP / p / "meta.json").read_text())["z_mm"])
            blank = blank_mask(p, z, dev)
            proj = None
            for cond, (level, k) in CONDITIONS.items():
                stored = v2.BP / p / f"bank_pl_{level}_v{k}.npy"
                if stored.exists():
                    vol = torch.from_numpy(np.load(stored).astype(np.float32)).to(dev)
                else:  
                    assert level == "full" and k > 1, (p, cond)
                    geo = bp.Geometry(p)
                    zs = geo.image_z[bp.valid_slices(geo)]
                    assert np.allclose(zs, z), p
                    proj = np.load(bp.PAIR / p / "full_dose_projections.npy").astype(np.float32) if proj is None else proj
                    g, data = bp.sparse(geo, k), np.ascontiguousarray(proj[::k])
                    vol = torch.cat([bp.thick(g, data, zs[i : i + 8], dev) for i in range(0, len(zs), 8)]).clamp(-2000, 6000).round().float()
                for name in FILTERS:
                    y = APPLY[name](vol).masked_fill(blank, -1024).cpu().numpy()
                    bank = Filtered(p, f"pl_{a.fold}", y)
                    got = []
                    for i in range(0, len(z0s), 16):
                        x = torch.stack([bank.slab(z0, False, 0.0) for z0 in z0s[i : i + 16]]).to(dev)
                        got.append(v1.teach(teacher, x)[0].float().cpu().numpy())
                    res[f"{name}_{cond}"] = np.concatenate(got)
            path = OUT / "patients" / f"{p}.npz"
            np.savez_compressed(path.with_suffix(".tmp.npz"), **res)
            path.with_suffix(".tmp.npz").replace(path)
            print(a.fold, p, len(z0s), flush=True)
    assemble(a.fold)



def stats(x, t):
    """Per-patient sufficient statistics of the feature-mean R²: squared error, target sum, target square sum, slabs."""
    return ((x - t) ** 2).sum(0, dtype=np.float64), t.sum(0, dtype=np.float64), (t.astype(np.float64) ** 2).sum(0), len(t)


def r2_from(S, w):
    """R² (mean over features of 1 - SSE / SST, target mean over the pooled slabs) for patient weights w (draws, patients)."""
    sse, st, st2, n = (np.stack([s[i] for s in S]) for i in range(4))
    w = np.atleast_2d(w).astype(np.float64)
    N = w @ n
    sst = w @ st2 - (w @ st) ** 2 / N[:, None]
    return np.mean(1 - (w @ sse) / sst, 1)


def boot_weights(n, rng, draws=BOOT):
    return np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)])


def summarise(reference="", suffix=""):
    'reference, suffix: another measurement-route model for the reference rows and paired differences (e.g.'
    assert bool(reference) == bool(suffix)
    if not reference:
        for f in range(5):
            assemble(f)
    files = sorted((OUT / "patients").glob("*.npz"))
    data = {f.stem: dict(np.load(f)) for f in files}
    ours = {p: dict(np.load(ROOT / "results" / f"{reference or MODEL}_stress" / "patients" / f"{p}.npz")) for p in data}
    for p in data:
        assert np.allclose(data[p]["z0"], ours[p]["z0"]) and np.allclose(data[p]["image_full"], ours[p]["image_full"], atol=0.1 if reference else 1e-5), p
    V = {p: vendor(p) for p in data}
    groups = {"chest": [p for p in data if p[0] == "C"], "abdomen": [p for p in data if p[0] == "L"],
              "abdomen GE": [p for p in data if p[0] == "L" and V[p] == "GE"],
              "abdomen Siemens": [p for p in data if p[0] == "L" and V[p] == "SI"]}  # fmt: skip
    rng = np.random.default_rng(20261126)
    rows, check = [], []
    for g, ids in groups.items():
        if not ids:
            continue
        W = boot_weights(len(ids), rng)
        one = np.ones((1, len(ids)))
        for cond in CONDITIONS:
            okey = lambda p: "raw_" + (SUPPLIED[p[0]] if cond == "supplied_low" else cond)  # noqa: E731
            So = [stats(ours[p][okey(p)], data[p]["image_full"]) for p in ids]
            eo, bo = r2_from(So, one)[0], r2_from(So, W)
            lab = cond if cond != "supplied_low" else "supplied_low (10% chest, 25% abdomen)"
            rows.append({"group": g, "patients": len(ids), "condition": lab, "method": "measurement route", "r2": eo,
                         "r2_low": np.quantile(bo, 0.025), "r2_high": np.quantile(bo, 0.975)})  # fmt: skip
            for name in FILTERS:
                S = [stats(data[p][f"{name}_{cond}"], data[p]["image_full"]) for p in ids]
                e, b = r2_from(S, one)[0], r2_from(S, W)
                rows.append({"group": g, "patients": len(ids), "condition": lab, "method": name, "r2": e, "r2_low": np.quantile(b, 0.025),
                             "r2_high": np.quantile(b, 0.975), "measurement_minus_method": eo - e,
                             "difference_low": np.quantile(bo - b, 0.025), "difference_high": np.quantile(bo - b, 0.975)})  # fmt: skip
                if name == "none":  
                    pk = lambda p: okey(p).replace("raw_", "plain_")  # noqa: E731
                    ref = r2_from([stats(ours[p][pk(p)], data[p]["image_full"]) for p in ids], one)[0]
                    check.append({"group": g, "condition": cond, "none": e, "stored_reconstruct_then_encode": ref})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"summary{suffix}.csv", index=False)
    pd.DataFrame(check).to_csv(OUT / f"check_none_vs_stored{suffix}.csv", index=False)
    pd.set_option("display.width", 250)
    print(frame.pivot_table(index=["group", "condition"], columns="method", values="r2", sort=False).round(3).to_string())
    print(pd.DataFrame(check).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "summarise"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reference", default="", help="summarise: measurement-route model for the reference rows (default raw_encoder_v10)")
    ap.add_argument("--suffix", default="", help="summarise: with --reference, suffix of the output files (e.g. _v11)")
    args = ap.parse_args()
    run(args) if args.mode == "run" else summarise(args.reference, args.suffix)
