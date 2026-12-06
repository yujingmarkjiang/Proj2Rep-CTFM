'Measured inference cost of every route on one GPU: seconds per examination and peak GPU memory, by stage.'

import argparse
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
OUT = ROOT / "results" / "benchmark_inference_cost"
DENOISER, RAW, IMAGE = "sinogram_denoiser_v3", "raw_encoder_v10", "plain_encoder_v10"
NETS = ["redcnn", "fbpconvnet", "wganvgg", "wganvgg_v2"]
PER_GROUP = 3


def chosen():
    import benchmark_learned_restoration as bl
    from compare_fold0 import vendor

    frame = bl.frame_all()
    out = []
    for letter in "CL":
        for v in ("GE", "SI"):
            ids = sorted(p for p in frame.patient if p[0] == letter and vendor(p) == v)[:PER_GROUP]
            out += [(p, int(frame.fold[frame.patient == p].iloc[0]), v) for p in ids]
    return out


def others(gpu):
    """Utilisation (%) and memory (MiB) of the physical GPU, and the memory of this process, from nvidia-smi."""
    q = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout.strip().split(",")  # fmt: skip
    apps = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=False).stdout  # fmt: skip
    rows = [r.split(",") for r in apps.strip().splitlines() if r.strip()]
    mine = sum(float(m) for pid, m in rows if int(pid) == os.getpid() and m.strip().isdigit())
    return float(q[0]), float(q[1]), mine, len(rows)


class Stage:
    """Wall time between two synchronisations and the peak allocated memory in between."""

    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        torch.cuda.synchronize(self.dev)
        torch.cuda.reset_peak_memory_stats(self.dev)
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize(self.dev)
        self.seconds = time.perf_counter() - self.t
        self.peak = torch.cuda.max_memory_allocated(self.dev) / 2**20


def count(m):
    return sum(p.numel() for p in m.parameters())


@torch.inference_mode()
def one(p, fold, gpu, dev, filters, record=True):
    import benchmark_learned_restoration as bl
    import raw_backproject as bp
    import raw_encoder_stress as st
    import train_raw_encoder as v1
    import train_raw_encoder_v2 as v2
    import train_sinogram_denoiser as sd
    from benchmark_classical_filters import APPLY
    from ct_pilot import load_model

    sd.CKPT = ROOT / "checkpoints" / DENOISER
    ref = np.load(ROOT / "results" / RAW / f"fold{fold}.npz", allow_pickle=True)
    z0s = ref["z0"][ref["patient"].astype(str) == p]
    geo = bp.Geometry(p)
    keep = bp.valid_slices(geo)
    z = geo.image_z[keep]
    full = np.load(bp.PAIR / p / "full_dose_projections.npy").astype(np.float32)  
    scanner = torch.from_numpy(np.load(bp.FULL / p / "full_dose_images.npy", mmap_mode="r")[keep].astype(np.float32))
    blank = (F.avg_pool2d(scanner[:, None], 512 // bp.SIZE)[:, 0] < -1500).to(dev)
    util, mem, mine, procs = others(gpu)
    info = {"patient": p, "fold": fold, "vendor": geo.vendor, "views": full.shape[0], "detector_rows": full.shape[1],
            "detector_columns": full.shape[2], "views_per_rotation": geo.n, "slices": len(z), "slabs": len(z0s),
            "gpu": gpu, "gpu_utilisation_before_percent": util, "gpu_memory_used_before_mib": mem,
            "gpu_memory_this_process_before_mib": mine, "gpu_processes_before": procs}  # fmt: skip
    rows = []

    def add(route, stage, s, params):
        rows.append({**info, "route": route, "stage": stage, "seconds": s.seconds, "peak_memory_mib": s.peak, "parameters": params})

    def student(name, raw_input):
        state = torch.load(ROOT / "checkpoints" / name / f"fold{fold}.pt", map_location=dev, weights_only=True)
        cond = any(k.startswith("film.") for k in state)
        enc = v2.Encoder(dev, cond=cond).to(dev).to(memory_format=torch.channels_last_3d)
        enc.load_state_dict(state)
        return enc.eval(), (v2.acq_vector(p, 1)[None].to(dev) if cond else None)

    def encode_student(enc, c, vol):
        for z0 in z0s:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc(st.slab(vol, z, z0), c)[0].float().cpu()

    def encode_teacher(teacher, vol):
        for z0 in z0s:
            v1.teach(teacher, st.slab(vol, z, z0))[0].float().cpu()

    def free(*objs):
        del objs
        gc.collect()
        torch.cuda.empty_cache()

    
    dn = sd.load(fold, dev)
    enc, c = student(RAW, True)
    with Stage(dev) as s:
        den = sd.denoise_scan(dn, full, dev)
    add("measurement", "denoiser", s, count(dn))
    with Stage(dev) as s:
        vol = st.volume(geo, den, z, dev)
    add("measurement", "backprojection", s, 0)
    with Stage(dev) as s:
        encode_student(enc, c, vol)
    add("measurement", "encoder", s, count(enc))
    del dn, enc, den, vol
    free()
    
    enc, c = student(IMAGE, False)
    with Stage(dev) as s:
        vol = st.volume(geo, full, z, dev)
    add("image", "backprojection", s, 0)
    with Stage(dev) as s:
        encode_student(enc, c, vol)
    add("image", "encoder", s, count(enc))
    del enc, vol
    free()
    
    teacher = load_model(dev).requires_grad_(False).eval()
    with Stage(dev) as s:
        plain = st.volume(geo, full, z, dev).masked_fill(blank, -1024)
    add("reconstruct_encode", "backprojection", s, 0)
    back = s
    with Stage(dev) as s:
        encode_teacher(teacher, plain)
    add("reconstruct_encode", "encoder", s, count(teacher))
    
    nets = [m for m in NETS if (bl.ckpt_dir(m) / f"fold{fold}.pt").exists()]
    for m in nets + (filters if record else filters[:1]):
        net = None
        if m in nets:
            net = bl.make(m).to(dev).to(memory_format=torch.channels_last).eval()
            net.load_state_dict(torch.load(bl.ckpt_dir(m) / f"fold{fold}.pt", map_location=dev, weights_only=True))
        rows.append({**info, "route": m, "stage": "backprojection", "seconds": back.seconds, "peak_memory_mib": back.peak, "parameters": 0,
                     "reused_from": "reconstruct_encode"})  # fmt: skip
        with Stage(dev) as s:
            vol = (bl.restore(net, plain) if net is not None else APPLY[m](plain)).masked_fill(blank, -1024)
        add(m, "restoration", s, count(net) if net is not None else 0)
        with Stage(dev) as s:
            encode_teacher(teacher, vol)
        add(m, "encoder", s, count(teacher))
        del net, vol
        free()
    del teacher, plain
    free()
    return rows


def run(a):
    from benchmark_classical_filters import APPLY

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    dev = "cuda:0"
    filters = [f for f in APPLY if f != "none"] if a.filters else []
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(r, *c) for r in range(1, a.reps + 1) for c in chosen() if not (OUT / f"rep{r}_{c[0]}.csv").exists()]
    print("patients", [c[0] for c in chosen()], "to do", len(todo), flush=True)
    if not todo:
        return
    p, fold, _ = chosen()[0]
    t = time.time()
    one(p, fold, a.gpu, dev, filters, record=False)  
    print("warm-up", p, round(time.time() - t), "s", flush=True)
    for r, p, fold, v in todo:
        t = time.time()
        rows = pd.DataFrame(one(p, fold, a.gpu, dev, filters))
        rows.insert(0, "repetition", r)
        rows.to_csv(OUT / f"rep{r}_{p}.tmp", index=False)
        (OUT / f"rep{r}_{p}.tmp").replace(OUT / f"rep{r}_{p}.csv")
        tot = rows.groupby("route", sort=False).seconds.sum().round(1).to_dict()
        print(r, p, v, "gpu util before", rows.gpu_utilisation_before_percent.iloc[0], tot, "wall", round(time.time() - t), flush=True)


def summarise(a):
    d = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("rep*_*.csv"))], ignore_index=True)
    d["region"] = np.where(d.patient.str[0] == "C", "chest", "abdomen")
    d.to_csv(OUT.parent / "benchmark_inference_cost_patients.csv", index=False)
    stages = ["denoiser", "backprojection", "restoration", "encoder"]
    key = ["repetition", "region", "patient", "route"]
    sec = d.pivot_table(index=key, columns="stage", values="seconds", sort=False).reindex(columns=stages)
    par = d.pivot_table(index=key, columns="stage", values="parameters", sort=False).reindex(columns=stages)
    per = sec.add_suffix("_seconds")
    per["total_seconds"] = sec.sum(1)
    per["peak_memory_mib"] = d.groupby(key, sort=False).peak_memory_mib.max()
    for c in ("views", "slices", "slabs", "gpu_utilisation_before_percent", "gpu_memory_used_before_mib", "gpu_memory_this_process_before_mib"):
        per[c] = d.groupby(key, sort=False)[c].first()
    for s in ("denoiser", "restoration", "encoder"):
        per[f"{s}_parameters"] = par[s]
    per = per.reset_index()
    rows = []
    for (rep, region, route), g in per.groupby(["repetition", "region", "route"], sort=False):
        row = {"repetition": rep, "region": region, "route": route, "patients": len(g), "patient_ids": " ".join(g.patient)}
        for c in ["total_seconds", *[f"{s}_seconds" for s in stages], "peak_memory_mib"]:
            row |= {f"{c}_mean": g[c].mean(), f"{c}_min": g[c].min(), f"{c}_max": g[c].max()}
        for c in ("views", "slices", "slabs", "gpu_utilisation_before_percent", "gpu_memory_used_before_mib"):
            row |= {f"{c}_mean": g[c].mean(), f"{c}_min": g[c].min(), f"{c}_max": g[c].max()}
        row["gpu_memory_this_process_before_mib_max"] = g.gpu_memory_this_process_before_mib.max()
        for s in ("denoiser", "restoration", "encoder"):
            row[f"{s}_parameters"] = g[f"{s}_parameters"].iloc[0]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT.parent / "benchmark_inference_cost.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["repetition", "region", "route", "patients", "total_seconds_mean", "total_seconds_min", "total_seconds_max", "denoiser_seconds_mean",
            "backprojection_seconds_mean", "restoration_seconds_mean", "encoder_seconds_mean", "peak_memory_mib_max", "gpu_utilisation_before_percent_mean"]  # fmt: skip
    print(out[show].round(2).to_string(index=False))
    print(out[["region", "views_mean", "views_min", "views_max", "slices_mean", "slices_min", "slices_max", "slabs_mean"]].drop_duplicates().round(0).to_string(index=False))
    print(out[["route", "denoiser_parameters", "restoration_parameters", "encoder_parameters"]].drop_duplicates().to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "summarise"])
    ap.add_argument("--gpu", type=int, default=0, help="physical GPU index (nvidia-smi)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--filters", action="store_true")
    args = ap.parse_args()
    {"run": run, "summarise": summarise}[args.mode](args)
