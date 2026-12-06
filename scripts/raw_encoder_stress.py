'Stress test of the release raw-CT encoder: lower dose and fewer views than it was trained on.'

import argparse
import json
import re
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
import train_sinogram_denoiser as sd  # noqa: E402

ROOT = base.ROOT
MODEL, DENOISER = "raw_encoder_v7_denoised_both", "sinogram_denoiser_v2"  
OUT = ROOT / "results" / "raw_encoder_v7_stress"
CONDITIONS = [("dose", 1.0), ("dose", 0.25), ("dose", 0.10), ("dose", 0.05), ("dose", 0.025), ("views", 2), ("views", 4), ("views", 8)]


def label(kind, value):
    return f"{kind}_{value:g}"


noise_scale, sparse = sd.noise_scale, bp.sparse


def volume(geo, data, zs, device):
    return torch.cat([bp.thick(geo, data, zs[i : i + 8], device) for i in range(0, len(zs), 8)])


def slab(vol, z, z0):
    keep = np.flatnonzero(np.abs(z - z0) <= base.HALF)
    x = vol[keep[0] : keep[-1] + 1]
    if z[keep[0]] > z[keep[-1]]:
        x = x.flip(0)
    x = (x.clamp(-1024, 2048) + 1024) / 3072
    return F.interpolate(x[None, None], v2.IMAGE_SHAPE, mode="trilinear", align_corners=False)


@torch.inference_mode()
def run(a):
    from ct_pilot import load_model

    OUT.mkdir(parents=True, exist_ok=True)
    dev = a.device
    swin = MODEL.startswith(("swin", "dale"))  
    reuse = a.reuse_v12_frozen
    if reuse and not re.fullmatch(r"(raw|plain)_encoder_v12_seed[0-9]+", MODEL):
        raise ValueError("--reuse-v12-frozen requires a CT-FM v12 training seed repeat")
    if swin:
        import importlib

        teachers = importlib.import_module("teachers_dale" if MODEL.startswith("dale") else "teachers")

        teacher, teach = teachers.teacher(dev), teachers.teach
    elif not reuse:
        teacher, teach = load_model(dev).requires_grad_(False).eval(), v1.teach
    sd.CKPT = ROOT / "checkpoints" / DENOISER
    todo = []
    for fold in a.folds:
        with np.load(ROOT / "results" / MODEL / f"fold{fold}.npz") as ref:
            todo += [(fold, p) for p in dict.fromkeys(ref["patient"].tolist())]
        if fold in base.LOMO:  
            assert not any(v2.acquisition_vendor(p).startswith(base.LOMO[fold]) for f, p in todo if f == fold), fold
            print(f"fold id {fold}: {sum(f == fold for f, _ in todo)} test patients, none from {base.LOMO[fold]}", flush=True)
    todo = sorted(todo, key=lambda t: t[1])[a.part :: a.parts]
    if a.limit:
        todo = todo[: a.limit]
    models = {}
    references = {}
    for fold, p in sorted(todo):
        path = OUT / "patients" / f"{p}.npz"
        if path.exists():
            continue
        if fold not in models:
            models.clear()
            with np.load(ROOT / "results" / MODEL / f"fold{fold}.npz") as f:
                references = {key: f[key] for key in ("patient", "z0", "image_full", "image_low")}
            state = torch.load(ROOT / "checkpoints" / MODEL / f"fold{fold}.pt", map_location=dev, weights_only=True)
            cond = any(k.startswith("film.") for k in state)  
            enc = (teachers.Student() if swin else v2.Encoder(dev, cond=cond)).to(dev).to(memory_format=torch.channels_last_3d)
            enc.load_state_dict(state)
            models[fold] = (enc.eval(), None if a.plain_input else sd.load(fold, dev))
        enc, dn = models[fold]
        m = references["patient"] == p
        res = {key: references[key][m] for key in ("z0", "image_full", "image_low")}
        z0s = res["z0"]
        if reuse:
            source = ROOT / "results/raw_encoder_v12_stress/patients" / f"{p}.npz"
            with np.load(source) as cached:
                for key in res:
                    np.testing.assert_array_equal(cached[key], res[key])
                for kind, value in CONDITIONS:
                    key = f"plain_{label(kind, value)}"
                    res[key] = cached[key]
                    if res[key].shape != res["image_full"].shape or not np.isfinite(res[key]).all():
                        raise ValueError(f"{source}: invalid frozen-teacher array {key}")
        geo = bp.Geometry(p)
        keep = bp.valid_slices(geo)
        z = geo.image_z[keep]
        
        if not reuse:
            scanner = torch.from_numpy(np.load(bp.FULL / p / "full_dose_images.npy", mmap_mode="r")[keep].astype(np.float32))
            blank = (F.avg_pool2d(scanner[:, None], 512 // bp.SIZE)[:, 0] < -1500).to(dev)
        full = np.load(bp.PAIR / p / "full_dose_projections.npy").astype(np.float32)
        low = np.load(bp.PAIR / p / "low_dose_projections.npy").astype(np.float32)
        for kind, value in CONDITIONS:
            if kind == "dose":
                s = 0.0 if value == 1 else noise_scale(p, value)
                g, data = geo, full + s * (low - full) if s else full
            else:
                g, data = sparse(geo, value), np.ascontiguousarray(full[::value])
            plain = volume(g, data, z, dev) if dn is None or not reuse else None
            raw = plain if dn is None else volume(g, sd.denoise_scan(dn, data, dev), z, dev)
            vols = {"raw": raw}
            if not reuse:
                vols["plain"] = plain.masked_fill(blank, -1024)
            c = v2.acq_vector(p, value if kind == "views" else 1)[None].to(dev) if getattr(enc, "film", None) is not None else None
            for name, vol in vols.items():
                got = []
                for z0 in z0s:
                    x = slab(vol, z, z0)
                    if name == "raw":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            got.append(enc(x, c)[0].float().cpu().numpy()[0])
                    else:
                        got.append(teach(teacher, x)[0].float().cpu().numpy()[0])
                res[f"{name}_{label(kind, value)}"] = np.stack(got)
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path.with_suffix(".tmp.npz"), **res)
        path.with_suffix(".tmp.npz").replace(path)
        print(fold, p, geo.vendor, len(z0s), flush=True)


def r2(x, t):
    return float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))


def summarise(required_folds=None):
    files = sorted(p for p in (OUT / "patients").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if required_folds is not None:
        expected = set()
        for fold in required_folds:
            with np.load(ROOT / "results" / MODEL / f"fold{fold}.npz") as ref:
                patients = set(ref["patient"].tolist())
            if expected & patients:
                raise ValueError(f"{MODEL}: duplicate held-out patients across folds")
            expected.update(patients)
        actual = {f.stem for f in files}
        if actual != expected:
            raise ValueError(f"{MODEL}: missing {len(expected - actual)}, unexpected {len(actual - expected)} patients")
    data = {}
    for f in files:
        with np.load(f) as patient:
            data[f.stem] = dict(patient)
    rng = np.random.default_rng(20261121)
    rows = []
    for region, letter in (("chest", "C"), ("abdomen", "L")):
        ids = [p for p in data if p[0] == letter]
        if not ids:
            continue
        draws = [rng.choice(ids, len(ids)) for _ in range(300)]
        for kind, value in CONDITIONS:
            for pipe in ("raw", "plain"):
                key = f"{pipe}_{label(kind, value)}"
                stat = lambda who: r2(np.concatenate([data[p][key] for p in who]), np.concatenate([data[p]["image_full"] for p in who]))  # noqa: E731
                boot = [stat(d) for d in draws]
                rows.append({"region": region, "patients": len(ids), "condition": label(kind, value), "pipeline": pipe, "r2": stat(ids),
                             "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975))})  # fmt: skip
        
        has = [p for p in ids if not np.isnan(data[p]["image_low"][:, 0]).any()]
        if has:
            pair = lambda who: (np.concatenate([data[p]["image_low"] for p in who]), np.concatenate([data[p]["image_full"] for p in who]))  # noqa: E731
            key = f"raw_{label('dose', sd.SUPPLIED[letter])}"
            both = lambda who: r2(np.concatenate([data[p][key] for p in who]), pair(who)[1]) - r2(*pair(who))  # noqa: E731
            draws = [rng.choice(has, len(has)) for _ in range(300)]
            for name, f in (("scanner_low_image", lambda w: r2(*pair(w))), ("raw_minus_scanner", both)):
                boot = [f(d) for d in draws]
                rows.append({"region": region, "patients": len(has), "condition": f"supplied_low_{sd.SUPPLIED[letter]:g}", "pipeline": name,
                             "r2": f(has), "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975))})  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(frame[frame.pipeline.isin(["scanner_low_image", "raw_minus_scanner"])].round(3).to_string(index=False))
    print(frame[frame.pipeline.isin(["raw", "plain"])].pivot_table(index=["region", "condition"], columns="pipeline", values="r2", sort=False).round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["run", "summarise"])
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--denoiser", default=DENOISER)
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default="", help="results folder name (default: <model>_stress)")
    p.add_argument("--require-complete", action="store_true", help="check full patient coverage before summarising the requested folds")
    p.add_argument("--reuse-v12-frozen", action="store_true",
                   help="reuse the identical frozen CT-FM comparator after checking slab positions and teacher targets")
    p.add_argument("--plain-input", action="store_true", help="no measurement denoiser before the encoder (comparator)")
    a = p.parse_args()
    MODEL, DENOISER = a.model, a.denoiser
    OUT = ROOT / "results" / (a.out or f"{MODEL}_stress")
    run(a) if a.mode == "run" else summarise(a.folds if a.require_complete else None)
