'Leave-one-manufacturer-out diagnosis (2026-11-28): fold-id-10 encoders on GE test patients with slab centres on the'
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_encoder as v1
import train_raw_encoder_v2 as v2
import train_raw_vs_image as base
from viewfix_bn import slabs, r2

@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", required=True)
    a.add_argument("--dz", type=float, nargs="+", default=[0.0, 1.5, 6.0])
    a.add_argument("--fold", type=int, default=10)
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--out", default="fold10")
    a.add_argument("--level", default="full")
    a = a.parse_args()
    out = base.ROOT / "results/lomo_diag" / f"slabs_{a.out}.npz"
    assert not out.exists(), out
    from ct_pilot import load_model
    teacher = load_model(a.device).requires_grad_(False).eval()
    ref = np.load(base.ROOT / "results/raw_encoder_lomo" / f"fold{a.fold}.npz")
    P, Z = ref["patient"].astype(str), ref["z0"]
    encs = {}
    for m in a.models:
        name, tag = m.split(":")
        e = v2.Encoder(a.device).to(memory_format=torch.channels_last_3d)
        e.load_state_dict(torch.load(base.ROOT / "checkpoints" / name / f"fold{a.fold}.pt", map_location=a.device, weights_only=True))
        encs[m] = (e.eval(), tag)
    rows = []
    res = {"target": [], **{m: [] for m in a.models}}
    for p in dict.fromkeys(P.tolist()):
        scan = base.Scan(p, "image", "full")
        bz = v2.Bank(p, f"lomo_{a.fold}", False).z
        for dz in a.dz:
            z0 = np.clip(Z[P == p] + dz, scan.lo, scan.hi)
            y = torch.stack([v1.teacher_slab(scan, z) for z in z0])
            res["target"].append(torch.cat([v1.teach(teacher, y[i:i + 16].to(a.device))[0] for i in range(0, len(y), 16)]).float().cpu().numpy())
            cache = {}
            for m, (e, tag) in encs.items():
                if tag not in cache:
                    cache[tag] = slabs(p, z0, tag, a.fold, a.level, 1)
                x = cache[tag]
                o = []
                for i in range(0, len(x), 16):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o.append(e(x[i:i + 16].to(a.device))[0].float().cpu().numpy())
                res[m].append(np.concatenate(o))
            for z in z0:
                rows.append((p, dz, z, int((np.abs(bz - z) <= base.HALF).sum()), int((np.abs(scan.z - z) <= base.HALF).sum())))
        print(p, flush=True)
    res = {k: np.concatenate(v) for k, v in res.items()}
    res.update(patient=np.array([r[0] for r in rows]), dz=np.array([r[1] for r in rows]), z0=np.array([r[2] for r in rows]),
               slices_input=np.array([r[3] for r in rows]), slices_image=np.array([r[4] for r in rows]))
    np.savez_compressed(out, **res)
    reg = np.char.startswith(res["patient"], "L")
    for name, s in (("abdomen", reg), ("chest", ~reg)):
        for dz in a.dz:
            k = s & (res["dz"] == dz)
            t = res["target"][k]
            print(f"\n{name} dz {dz:g}: slabs {k.sum()}, input slices {dict(zip(*np.unique(res['slices_input'][k], return_counts=True)))}, image slices {dict(zip(*np.unique(res['slices_image'][k], return_counts=True)))}")
            for m in a.models:
                x = res[m][k]; e = x - t
                print(f"  {m:28s} R2 {r2(x, t):.3f}  offset removed {r2(x - e.mean(0), t):.3f}  |offset| {np.linalg.norm(e.mean(0)):.1f}")

if __name__ == "__main__":
    main()
