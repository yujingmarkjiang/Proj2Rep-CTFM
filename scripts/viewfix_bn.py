'Is the Siemens-abdomen failure a BatchNorm train/inference gap? (2026-11-27 diagnostic)'

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_encoder_v2 as v2  # noqa: E402
import train_raw_vs_image as base  # noqa: E402
from compare_fold0 import vendor  # noqa: E402

ROOT = base.ROOT


def group(p):
    return "chest" if p[0] == "C" else "abd GE" if vendor(p) == "GE" else "abd SI"


def r2(x, t):
    return float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))


def slabs(p, z0s, tag, fold, level, k):
    """Bank slabs at the given centres (same steps as Bank.slab outside training, for any stored condition)."""
    b = v2.Bank(p, f"{tag}{fold}", False)
    out = []
    for z0 in z0s:
        keep = np.flatnonzero(np.abs(b.z - z0) <= base.HALF)
        x = b.vol(level, k, slice(keep[0], keep[-1] + 1))
        if b.z[keep[0]] > b.z[keep[-1]]:
            x = x.flip(-3)
        x = (x.clamp(-1024, 2048) + 1024) / 3072
        out.append(F.interpolate(x[None, None], v2.IMAGE_SHAPE, mode="trilinear", align_corners=False)[0])
    return torch.stack(out)


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--tag", default="dn3_")
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--modes", nargs="+", default=["eval", "train"])
    a.add_argument("--levels", nargs="+", default=["full", "low"])
    a.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8])
    a.add_argument("--out", default="")
    a.add_argument("--dz", type=float, default=0.0, help="shift every slab centre by this many mm (targets are recomputed with the image encoder)")
    a.add_argument("--body", default="CL")
    a = a.parse_args()
    ref = np.load(ROOT / "results/raw_encoder_v10" / f"fold{a.fold}.npz", allow_pickle=True)
    P = ref["patient"].astype(str)
    state = torch.load(ROOT / "checkpoints" / a.model / f"fold{a.fold}.pt", map_location=a.device, weights_only=True)
    enc = v2.Encoder(a.device, cond=False).to(memory_format=torch.channels_last_3d)
    enc.load_state_dict({k: v for k, v in state.items() if not k.startswith("film.")})
    items, X = [], []
    Z0, TT = ref["z0"].copy(), ref["image_full"].copy()
    if a.dz:
        import train_raw_encoder as v1
        from ct_pilot import load_model

        teacher = load_model(a.device).requires_grad_(False).eval()
    for p in dict.fromkeys(P.tolist()):
        if p == "L035" or p[0] not in a.body:
            continue
        rows = np.flatnonzero(P == p)
        if a.dz:
            scan = base.Scan(p, "image", "full")
            Z0[rows] = np.clip(Z0[rows] + a.dz, scan.lo, scan.hi)
            y = torch.stack([v1.teacher_slab(scan, z) for z in Z0[rows]])
            TT[rows] = torch.cat([v1.teach(teacher, y[i : i + 16].to(a.device))[0] for i in range(0, len(y), 16)]).cpu().numpy()
        for level in a.levels:
            for k in a.views:
                if not (v2.BP / p / f"bank_{a.tag}{a.fold}_{level}_v{k}.npy").exists():
                    continue
                x = slabs(p, Z0[rows], a.tag, a.fold, level, k)
                X.append(x.half())
                items += [(p, level, k, r) for r in rows]
        print(p, flush=True)
    X = torch.cat(X)
    T = TT[[i[3] for i in items]]
    G = np.array([group(i[0]) for i in items])
    L = np.array([i[1] for i in items])
    K = np.array([i[2] for i in items])
    res = {"patient": np.array([i[0] for i in items]), "level": L, "k": K, "target": T}
    for mode in a.modes:
        m = copy.deepcopy(enc)
        m.eval() if mode == "eval" else m.train()
        out = np.zeros((len(X), 512), np.float32)
        order = torch.arange(len(X)) if mode == "eval" else torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
        for i in range(0, len(order) - (len(order) % 16 if mode != "eval" else 0), 16):
            idx = order[i : i + 16]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[idx.numpy()] = m(X[idx].float().to(a.device))[0].float().cpu().numpy()
        res[mode] = out
        done = np.zeros(len(X), bool)
        done[order[: len(order) - (len(order) % 16 if mode != "eval" else 0)].numpy()] = True
        print(f"\n{a.model} {a.tag} dz {a.dz:g} mm BatchNorm mode: {mode}   (R2 / R2 with group offset removed)")
        for g in ("chest", "abd GE", "abd SI"):
            cells = []
            for level in a.levels:
                for k in a.views:
                    s = (G == g) & (L == level) & (K == k) & done
                    if s.sum():
                        e = out[s] - T[s]
                        cells.append(f"{level} v{k}: {r2(out[s], T[s]):.3f}/{r2(out[s] - e.mean(0), T[s]):.3f}")
            print(f"  {g:7s} " + "  ".join(cells))
    (ROOT / "results/viewfix_diag").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "results/viewfix_diag" / f"bn_{a.out or a.model}_{a.tag}{f'dz{a.dz:g}' if a.dz else ''}.npz", **res)


if __name__ == "__main__":
    main()
