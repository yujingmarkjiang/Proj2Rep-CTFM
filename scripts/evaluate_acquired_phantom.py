"""Prepare and score the two AAPM physical dose acquisitions using the locked v12 release."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import convert_projection_full as cv
import numpy as np
import pandas as pd
import torch
from phantom_acr import convert_projections

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "release/proj2rep"))
from proj2rep.data import STEP, Case, slab_rows, to_input
from proj2rep.evaluate import embed
from proj2rep.geometry import Conventions, Geometry, reconstruct, reference
from proj2rep.models import denoise_scan, load_teacher, teach
from proj2rep.train_denoiser import load as load_denoiser
from proj2rep.train_encoder import load as load_encoder

RAW = ROOT / "data/raw/public/aapm_2016_acr"
DATA = ROOT / "data/processed/aapm_2016_acr"
RESULTS = ROOT / "results/aapm_2016_acr"
WEIGHTS = ROOT / "release/proj2rep_weights"
DOSES = {"full": 200, "quarter": 50}


def align_table(out, dose):
    
    
    image = next(cv.members(RAW / f"images_{dose}.zip"))
    projection = next(cv.members(RAW / f"projections_{dose}.zip"))
    if (
        image.PatientPosition != "FFS"
        or projection.PatientPosition != image.PatientPosition
        or image.FrameOfReferenceUID != projection.FrameOfReferenceUID
        or image.AcquisitionNumber != projection.AcquisitionNumber
        or not np.isclose(float(image.SliceLocation), -float(image.ImagePositionPatient[2]))
    ):
        raise ValueError(f"{dose}: inconsistent patient frame or acquisition")
    with np.load(out / "proj_stored.views.npz") as raw, np.load(out / "views.npz") as views:
        arrays = dict(views)
        z = raw["z_mm"][: len(arrays["z_mm"]) * 4].astype(float)
        arrays["z_mm"] = -z.reshape(-1, 4).mean(axis=1)
        currents = np.percentile(raw["tube_current_ma"], [0, 50, 100]).tolist()
    lo, hi = np.asarray(json.loads((out / "image.json").read_text())["z_mm"])[[0, -1]]
    if arrays["z_mm"].min() > lo or arrays["z_mm"].max() < hi:
        raise ValueError(f"{dose}: projection coverage does not contain all image slices")
    temp = out / "views.tmp.npz"
    np.savez(temp, **arrays)
    temp.replace(out / "views.npz")
    qa = {
        "table_z_sign": -1,
        "acquisition": int(image.AcquisitionNumber),
        "exposure_mas": float(image.Exposure),
        "scanner_ctdivol_mgy": float(image.CTDIvol),
        "scanner_current_ma": float(image.XRayTubeCurrent),
        "projection_current_ma_min_median_max": currents,
        "z_range_mm": [float(lo), float(hi)],
    }
    (out / "acquisition.json").write_text(json.dumps(qa, indent=2) + "\n")


def prepare(dose):
    DATA.mkdir(parents=True, exist_ok=True)
    dest = DATA / dose
    if dest.exists():
        align_table(dest, dose)
        return
    archive = RAW / f"images_{dose}.zip"
    with tempfile.TemporaryDirectory(dir=DATA) as stage:
        out = Path(stage) / dose
        out.mkdir()
        images = cv.images(archive, out / "image_full")
        (out / "image_full.tmp.npy").replace(out / "image_full.npy")
        z = np.asarray(images["z_mm"])
        if not (np.diff(z) > 0).all() or not np.allclose(np.diff(z), np.diff(z)[0]):
            raise ValueError(f"{dose}: duplicate or irregular image positions")
        for d in cv.members(archive):
            if (
                float(d.Exposure) != DOSES[dose]
                or float(d.KVP) != 120
                or str(d.ConvolutionKernel) != "B30f"
                or float(d.SliceThickness) != 1
                or str(d.SeriesInstanceUID) != images["series"]
                or str(d.PatientPosition) != images["position"]
                or not np.allclose(d.ImageOrientationPatient, [1, 0, 0, 0, 1, 0])
                or not np.allclose(d.PixelSpacing, images["pixel_spacing_mm"])
                or not np.allclose(d.ImagePositionPatient[:2], images["origin_mm"])
            ):
                raise ValueError(f"{dose}: unexpected or varying scanner image geometry or acquisition")
        images["rows"], images["columns"] = images["shape"][1:]
        images["rotation_center_mm"] = images["collection_center_mm"][:2]
        (out / "image.json").write_text(json.dumps(images, indent=2) + "\n")
        _, geo = convert_projections(RAW / f"projections_{dose}.zip", out, images["position"])
        if geo["patient_position"] != images["position"] or geo["kvp"] != 120:
            raise ValueError(f"{dose}: projection and image headers disagree")
        align_table(out, dose)
        out.rename(dest)


@torch.inference_mode()
def score(dose, device):
    cases = {d: Case(DATA, d) for d in DOSES}
    full, quarter = cases.values()
    for key in ["origin_mm", "pixel_spacing_mm", "rotation_center_mm", "z_mm", "shape"]:
        np.testing.assert_allclose(full.image_meta[key], quarter.image_meta[key])
    lo = max(c.slab_range[0] for c in cases.values())
    hi = min(c.slab_range[1] for c in cases.values())
    centers = np.arange(lo, hi + 1e-6, STEP)
    if not len(centers):
        raise ValueError("No slab has matching physical coverage")
    case = cases[dose]
    geo = Geometry(case)
    zs = geo.image_z[geo.valid()]
    conv = Conventions(WEIGHTS / "convention.json")(geo)
    data = case.array("proj_full")
    teacher = load_teacher(ROOT / "models/pretrained/ct_fm/model.safetensors", device)
    enc = load_encoder(WEIGHTS, -1, device)
    dn = load_denoiser(WEIGHTS, -1, device)

    def teacher_run(x):
        return teach(teacher, x.to(device))

    def encoder_run(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return enc(x.to(device).contiguous(memory_format=torch.channels_last_3d))

    res = {"z0": centers}
    res["reference"] = embed(teacher_run, [full.image_slab(z) for z in centers])[0]
    res["scanner"] = embed(teacher_run, [case.image_slab(z) for z in centers])[0]
    for route, fn in [("frozen", teacher_run), ("measurement", encoder_run)]:
        proj = denoise_scan(dn, data, device) if route == "measurement" else data
        vol = reconstruct(geo, proj, zs, device, conv)
        inputs = []
        for z in centers:
            rows, flip = slab_rows(zs, z)
            slab = vol[rows].cpu()
            inputs.append(to_input(slab.flip(0) if flip else slab))
        res[route] = embed(fn, inputs)[0]
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS / f"{dose}.tmp.npz"
    np.savez_compressed(tmp, **res)
    tmp.replace(RESULTS / f"{dose}.npz")


@torch.inference_mode()
def check_geometry(device):
    
    
    rows = []
    for dose in DOSES:
        case = Case(DATA, dose)
        geo = Geometry(case)
        valid = geo.valid()
        zs = geo.image_z[valid[np.linspace(0, len(valid) - 1, 15, dtype=int)]]
        raw = reconstruct(
            geo, case.array("proj_full"), zs, device, Conventions(WEIGHTS / "convention.json")(geo)
        )
        scanner = reference(case, geo, zs).cpu().numpy()
        full = reference(Case(DATA, "full"), geo, zs).cpu().numpy()
        
        yy, xx = np.meshgrid(geo.y - geo.centre[1], geo.x - geo.centre[0], indexing="ij")
        mask = np.hypot(xx, yy) < 90
        for z, bp, im, fd in zip(zs, raw.cpu().numpy(), scanner, full, strict=True):
            rows.append(
                {
                    "dose": dose,
                    "z_mm": z,
                    "scanner_interior_sd_hu": im[mask].std(),
                    "bp_scanner_interior_r": np.corrcoef(bp[mask], im[mask])[0, 1],
                    "scanner_full_interior_r": np.corrcoef(im[mask], fd[mask])[0, 1],
                    "bp_scanner_interior_mae_hu": np.abs(bp[mask] - im[mask]).mean(),
                }
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "geometry_check.csv", index=False)


def report():
    rows = []
    baseline = {}
    for dose, exposure in DOSES.items():
        with np.load(RESULTS / f"{dose}.npz") as r:
            ref = r["reference"].astype(float)
            if dose == "full":
                ref0, z0 = ref, r["z0"]
            else:
                np.testing.assert_array_equal(z0, r["z0"])
                np.testing.assert_allclose(ref, ref0, rtol=0, atol=1e-5)
            for route in ["measurement", "frozen", "scanner"]:
                x = r[route].astype(float)
                rmse = float(np.sqrt(np.mean((x - ref) ** 2)))
                cosine = np.sum(x * ref, axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(ref, axis=1))
                if not np.isfinite(rmse) or not np.isfinite(cosine).all():
                    raise ValueError(f"Nonfinite {route} scores")
                if dose == "full":
                    baseline[route] = rmse
                rows.append(
                    {
                        "effective_mas": exposure,
                        "route": route,
                        "slabs": len(x),
                        "rmse": rmse,
                        "rmse_change": rmse - baseline[route],
                        "median_cosine": np.median(cosine),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "agreement.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "score", "geometry", "report"])
    p.add_argument("--dose", choices=DOSES, default="full")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.dose)
    elif args.action == "score":
        score(args.dose, args.device)
    elif args.action == "geometry":
        check_geometry(args.device)
    else:
        report()
