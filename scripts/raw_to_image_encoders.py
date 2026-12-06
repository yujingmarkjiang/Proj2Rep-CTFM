'Does the raw-to-image network let every image encoder read raw CT?'

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_backproject as bp  # noqa: E402

ROOT = bp.ROOT
CONDITIONS = ["scanner_full", "scanner_low", "restored_full", "restored_low", "plain_low"]
SEED = 20261120


def volume(patient, condition, restored):
    m = json.loads((bp.OUT / patient / "meta.json").read_text())
    s = slice(m["slices"][0], m["slices"][-1] + 1)
    kind, dose = condition.split("_")
    if kind == "scanner":
        path = bp.FULL / patient / f"{dose}_dose_images.npy"
        return np.load(path, mmap_mode="r")[s] if path.exists() else None
    path = (restored if kind == "restored" else bp.FINE) / patient / f"{dose}_dose.npy"
    if not path.exists():
        return None
    x = np.load(path, mmap_mode="r")
    if kind == "plain":  
        x = np.where(np.load(bp.FULL / patient / "full_dose_images.npy", mmap_mode="r")[s] > -1500, x, -1024).astype(np.int16)
    return x


def write(job):
    import nibabel as nib

    patient, condition, restored, folder = job
    hu = volume(patient, condition, restored)
    if hu is None:
        return None
    im = json.loads((bp.FULL / patient / "full_dose_images.json").read_text())
    m = json.loads((bp.OUT / patient / "meta.json").read_text())
    z = np.array(im["z_mm"])[m["slices"]]
    sx = im["pixel_spacing_mm"][0]
    lps = np.array([[0, 0, sx, im["origin_mm"][0]], [0, sx, 0, im["origin_mm"][1]],
                    [(z[-1] - z[0]) / (len(z) - 1), 0, 0, z[0]], [0, 0, 0, 1.0]])  
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps
    image = nib.Nifti1Image(np.clip(np.asarray(hu), -1024, 3000).astype(np.int16), ras)
    image.set_sform(ras, code=2)
    image.set_qform(None, code=0)
    path = folder / f"{folder.name.replace('_', '')}{patient}_{condition.replace('_', '')}.nii"  
    nib.save(image, path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"patient_id": path.stem, "patient": patient, "condition": condition, "nifti_path": str(path.relative_to(ROOT)),
            "nifti_sha256": digest, "bytes": path.stat().st_size, "source_shape": list(hu.shape)}  # fmt: skip


def export(a):
    restored = ROOT / "data/processed" / a.name
    folder = ROOT / "data/interim" / f"{a.name}_nifti"
    folder.mkdir(parents=True, exist_ok=True)
    patients = sorted(p.name for p in restored.iterdir() if (p / "low_dose.npy").exists())
    jobs = [(p, c, restored, folder) for p in patients for c in CONDITIONS]
    with ThreadPoolExecutor(a.workers) as pool:
        records = [r for r in pool.map(write, jobs) if r]
    out = ROOT / "results" / a.name / "encoder_manifest.json"
    out.write_text(json.dumps({"status": "passed", "patients": len(patients), "records": records}, indent=2) + "\n")
    print(len(patients), "patients", len(records), "volumes", round(sum(r["bytes"] for r in records) / 1e9, 1), "GB", out)


class Stack:
    """A volume with slice positions, as train_raw_encoder.teacher_slab expects."""

    def __init__(self, x, z):
        self.x, self.z = x, z


def ctfm(a):
    import torch
    import train_raw_encoder as v1
    import train_raw_vs_image as base
    from ct_pilot import load_model

    restored = ROOT / "data/processed" / a.name
    frame, _ = base.patients()
    frame = frame[frame.patient.map(lambda p: (restored / p / "low_dose.npy").exists())]
    teacher = load_model(a.device).requires_grad_(False).eval()
    scans = {p: base.Scan(p, "image", "full") for p in frame.patient}
    t = v1.grid(scans, frame)
    common = {"patient": t.patient.to_numpy().astype(str), "z0": t.z0.to_numpy(),
              "fraction": np.concatenate([np.linspace(0, 1, k) for k in t.groupby("patient", sort=False).size()])}  # fmt: skip

    def embed(condition):
        slab = np.full((len(t), v1.DIM), np.nan, np.float32)
        region = np.full((len(t), v1.GRID**2, v1.DIM), np.nan, np.float16)
        for p, rows in t.groupby("patient", sort=False):
            x = volume(p, condition, restored)
            if x is None:
                continue
            m = json.loads((bp.OUT / p / "meta.json").read_text())
            z = np.array(m["z_mm"])
            stack = Stack(x, z)
            batch = torch.stack([v1.teacher_slab(stack, z0) for z0 in rows.z0])
            with torch.inference_mode():
                for i in range(0, len(batch), 16):
                    s, r = v1.teach(teacher, batch[i : i + 16].to(a.device))
                    slab[rows.index[i : i + 16]] = s.cpu().numpy()
                    region[rows.index[i : i + 16]] = r.cpu().numpy()
        return slab, region

    done = {c: embed(c) for c in CONDITIONS + ["plain_full"]}
    for tag, kind in (("", "restored"), ("_plain", "plain")):
        out = ROOT / "results" / f"{a.name}{tag}_ctfm"
        out.mkdir(parents=True, exist_ok=True)
        res = dict(common)
        for key, c in (("image_full", "scanner_full"), ("image_low", "scanner_low"), ("raw_full", f"{kind}_full"), ("raw_low", f"{kind}_low")):
            res[key], res[f"{key}_regions"] = done[c]
        np.savez_compressed(out / "fold_all.npz", **res)
        print(out, len(t), "slabs", frame.patient.nunique(), "patients")



ENCODERS = {
    "glint": "data/processed/encoder_benchmark/glint/{id}.global.npy",
    "radfinder": "data/processed/encoder_benchmark/radfinder/{id}.features.npy",
    "nv_reason": "results/{name}/features/nv_reason/{id}_global.npy",
    "dale_ct_0": "results/{name}/features/dale_ct_0/global_features/{id}.npy",
    "dale_ct_1s": "results/{name}/features/dale_ct_1s/global_features/{id}.npy",
    "dale_ct_2s": "results/{name}/features/dale_ct_2s/global_features/{id}.npy",
}


def features(pattern, name, ids):
    paths = {i: ROOT / pattern.format(name=name, id=i) for i in ids}
    return {i: np.load(p).astype(np.float64).ravel() for i, p in paths.items() if p.exists()}


def agreement(x, t):
    """x, t: (patients, features). Variance of t explained, median centred cosine, retrieval of the own patient."""
    keep = t.std(0) > 1e-8
    x, t = x[:, keep], t[:, keep]
    mu, sd = t.mean(0), t.std(0)
    zx, zt = (x - mu) / sd, (t - mu) / sd
    r2 = 1 - ((x - t) ** 2).sum() / ((t - mu) ** 2).sum()
    cos = np.median((zx * zt).sum(1) / (np.linalg.norm(zx, axis=1) * np.linalg.norm(zt, axis=1)))
    d = (zx**2).sum(1)[:, None] - 2 * zx @ zt.T + (zt**2).sum(1)[None]
    return float(r2), float(cos), float((d.argmin(1) == np.arange(len(x))).mean())


def compare(a):
    manifest = json.loads((ROOT / "results" / a.name / "encoder_manifest.json").read_text())
    table = {}
    for r in manifest["records"]:
        table.setdefault(r["condition"], {})[r["patient"]] = r["patient_id"]
    result = {}
    rng = np.random.default_rng(SEED)
    for encoder, pattern in ENCODERS.items():
        folder = Path(encoder)
        f = features(pattern, a.name, [r["patient_id"] for r in manifest["records"]])
        ref = {p: f[i] for p, i in table["scanner_full"].items() if i in f}
        if len(ref) < 10:
            continue
        result[folder.name] = {"feature_dimension": len(next(iter(ref.values())))}
        vectors = {c: {p: f[i] for p, i in table.get(c, {}).items() if i in f and p in ref} for c in CONDITIONS[1:]}
        low = sorted(vectors["scanner_low"])
        for c, v in vectors.items():
            for subset, ps in (("all", sorted(v)), ("with_low_dose_image", [p for p in low if p in v])):
                if len(ps) < 10:
                    continue
                x, t = np.stack([v[p] for p in ps]), np.stack([ref[p] for p in ps])
                r2, cos, hit = agreement(x, t)
                boot = [agreement(x[i], t[i])[0] for i in (rng.integers(0, len(ps), len(ps)) for _ in range(500))]
                result[folder.name][f"{c}|{subset}"] = {
                    "patients": len(ps), "variance_explained": r2, "low": float(np.quantile(boot, 0.025)),
                    "high": float(np.quantile(boot, 0.975)), "cosine": cos, "retrieves_own_patient": hit}  # fmt: skip
                print(f"{folder.name:18s} {c:14s} {subset:20s} n={len(ps):3d} R2 {r2:+.3f} cos {cos:.3f} retrieval {hit:.2f}")
    (ROOT / "results" / a.name / "encoder_agreement.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["export", "ctfm", "compare"])
    p.add_argument("--name", default="raw_to_image_v1")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    {"export": export, "ctfm": ctfm, "compare": compare}[a.mode](a)
