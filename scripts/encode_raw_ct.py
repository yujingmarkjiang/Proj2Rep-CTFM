'Encode CT detector measurements without using any scanner image.'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raw_backproject as rb  # noqa: E402
import train_raw_encoder as v1  # noqa: E402
import train_raw_encoder_v2 as v2  # noqa: E402
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
FOV = 370.0  
MODEL = "raw_encoder_v2_long"  
RELEASE = "raw_encoder_v7_denoised_both"  
DENOISER = "sinogram_denoiser_v2"  


class RawGeometry(rb.Geometry):
    """Acquisition geometry with a grid that does not depend on any image."""

    def __init__(self, patient, fov=FOV, offset=(0.0, 0.0), thickness=1.25, spacing=1.0):
        'fov in mm; offset: grid centre relative to the rotation axis, mm.'
        super().__init__(patient)
        self.thickness, self.spacing = thickness, spacing
        p = json.loads((rb.PAIR / patient / "full_dose_projections.json").read_text())
        
        
        self.z_sign = (1 if self.vendor == "GE" else -1) * (-1 if self.head_first else 1)
        if self.z_sign != p["z_sign"]:
            raise ValueError(f"{patient}: table direction rule disagrees with the images")
        axis = (np.arange(rb.SIZE) + 0.5) * fov / rb.SIZE - fov / 2
        self.grid_x, self.grid_y = self.centre[0] + offset[0] + axis, self.centre[1] + offset[1] + axis  
        self.scanner_x, self.scanner_y, self.scanner_spacing = self.x, self.y, self.x[1] - self.x[0]
        self.x, self.y = self.grid_x, self.grid_y
        lo, hi = self.z.min() + base.HALF, self.z.max() - base.HALF
        self.centres = np.arange(lo, hi + 1e-6, base.STEP)  

    def slab_z(self, z0):
        return z0 + np.arange(-base.HALF, base.HALF + 0.5 * self.spacing, self.spacing)


WIDE = 500.0
SURVEY = ROOT / "results" / f"{MODEL}_rawonly" / "survey.json"


@torch.no_grad()
def outline(patient, device, dose="full"):
    """Bounding box of the body (mm, relative to the rotation axis) from a coarse back-projection."""
    geo = RawGeometry(patient, WIDE)
    data = np.load(rb.PAIR / patient / f"{dose}_dose_projections.npy", mmap_mode="r")
    zs = np.linspace(geo.z.min() + base.HALF, geo.z.max() - base.HALF, 9)
    vol = rb.backproject(geo, data, zs, device)
    solid = F.avg_pool2d((vol > -400).float()[:, None], 9, 1, 4)[:, 0] > 0.9  
    body = solid.any(0)
    axis = (np.arange(rb.SIZE) + 0.5) * WIDE / rb.SIZE - WIDE / 2
    xs, ys = axis[body.any(0).cpu().numpy()], axis[body.any(1).cpu().numpy()]
    return [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())]


def features(box):
    x0, x1, y0, y1 = box
    return [x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2, 1.0]


def survey(device):
    """Outline every patient and fit outline -> (field of view, centre) on the scanner's own choices."""
    frame, _ = base.patients()
    rows = {}
    for r in frame.itertuples():
        g = RawGeometry(r.patient)
        target = [float(g.scanner_spacing * rb.SIZE), float(g.scanner_x.mean() - g.centre[0]), float(g.scanner_y.mean() - g.centre[1])]
        rows[r.patient] = {"fold": int(r.fold), "box": outline(r.patient, device), "scanner": target}
        print(r.patient, [round(v) for v in rows[r.patient]["box"]], [round(v) for v in target], flush=True)
    x = np.array([features(v["box"]) for v in rows.values()])
    y = np.array([v["scanner"] for v in rows.values()])
    fold = np.array([v["fold"] for v in rows.values()])
    fits = {str(f): np.linalg.lstsq(x[fold != f], y[fold != f], rcond=None)[0].tolist() for f in sorted(set(fold))}
    fits["all"] = np.linalg.lstsq(x, y, rcond=None)[0].tolist()
    pred = np.stack([x[i] @ np.array(fits[str(fold[i])]) for i in range(len(x))])
    report = {"cross_fitted_mean_abs_error_mm": dict(zip(("field_of_view", "centre_x", "centre_y"), np.abs(pred - y).mean(0).round(1).tolist())),
              "fixed_370_centred_mean_abs_error_mm": dict(zip(("field_of_view", "centre_x", "centre_y"), np.abs(np.array([FOV, 0, 0]) - y).mean(0).round(1).tolist()))}  # fmt: skip
    print(report)
    SURVEY.parent.mkdir(parents=True, exist_ok=True)
    SURVEY.write_text(json.dumps({"patients": rows, "fits": fits, "report": report}, indent=1) + "\n")


def chosen_grid(patient, device, fit="all", dose="full"):
    """Field of view and centre for a patient from the measurements alone."""
    w = np.array(json.loads(SURVEY.read_text())["fits"][str(fit)])
    fov, cx, cy = np.array(features(outline(patient, device, dose))) @ w
    return float(np.clip(fov, 250, 500)), (float(cx), float(cy))


def prepare(volume):
    """HU slices ascending in z, (n, 256, 256) -> encoder input (1, 1, 24, 256, 256)."""
    x = (volume.clamp(-1024, 2048) + 1024) / 3072
    return F.interpolate(x[None, None], v2.IMAGE_SHAPE, mode="trilinear", align_corners=False)


def load(checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    cond = any(k.startswith("film.") for k in state)  
    model = v2.Encoder(device, cond=cond).to(memory_format=torch.channels_last_3d)
    model.load_state_dict(state)
    return model.eval()


def header(model, patient, device):
    """Acquisition descriptor for a conditioned encoder (None otherwise); all views kept."""
    return v2.acq_vector(patient)[None].to(device) if model.film is not None else None


@torch.inference_mode()
def encode(patient, dose, model, device, centres=None, auto=False, thickness=1.25, spacing=1.0, denoiser=None):
    """denoiser: a train_sinogram_denoiser.Denoiser applied to the measurements before back-projection."""
    grid = chosen_grid(patient, device, dose=dose) if auto else (FOV, (0.0, 0.0))
    geo = RawGeometry(patient, *grid, thickness=thickness, spacing=spacing)
    data = np.load(rb.PAIR / patient / f"{dose}_dose_projections.npy", mmap_mode="r")
    if denoiser is not None:
        import train_sinogram_denoiser as sd

        data = sd.denoise_scan(denoiser, data, device)
    centres = geo.centres if centres is None else centres
    slab, regions = [], []
    for z0 in centres:
        vol = rb.thick(geo, data, geo.slab_z(z0), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, r = model(prepare(vol), header(model, patient, device))
        slab.append(s.float().cpu().numpy()[0])
        regions.append(r.float().cpu().numpy()[0])
    return {"patient": np.array([patient] * len(centres)), "z0": np.asarray(centres), "slab": np.stack(slab),
            "regions": np.stack(regions).astype(np.float16)}  # fmt: skip


def scanner_on_grid(geo, scan, z0, device):
    """Scanner slices of the slab, resampled onto the fixed grid (air outside the scanner image)."""
    keep = np.flatnonzero(np.abs(scan.z - z0) <= base.HALF)
    x = torch.from_numpy(np.ascontiguousarray(scan.x[keep[0] : keep[-1] + 1])).float().to(device)
    if scan.z[keep[0]] > scan.z[keep[-1]]:
        x = x.flip(0)
    x = F.avg_pool2d(((x.clamp(-1024, 2048) + 1024) / 3072)[:, None], 512 // rb.SIZE)
    span = geo.scanner_spacing * rb.SIZE / 2
    cx, cy = geo.scanner_x.mean(), geo.scanner_y.mean()
    gx = torch.tensor((geo.grid_x - cx) / span, device=device, dtype=torch.float32)
    gy = torch.tensor((geo.grid_y - cy) / span, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([xx, yy], -1)[None].expand(len(x), -1, -1, -1)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
    return F.interpolate(x[None, None], v2.IMAGE_SHAPE, mode="trilinear", align_corners=False)


def scanner_extent(geo, device):
    """1 where the fixed grid lies inside the scanner image (a disc for GE, which blanks the corners)."""
    span = geo.scanner_spacing * rb.SIZE / 2
    gx = torch.tensor(geo.grid_x - geo.scanner_x.mean(), device=device, dtype=torch.float32)
    gy = torch.tensor(geo.grid_y - geo.scanner_y.mean(), device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    inside = (xx**2 + yy**2 <= span**2) if geo.vendor == "GE" else ((xx.abs() <= span) & (yy.abs() <= span))
    return inside.float()


@torch.inference_mode()
def validate(fold, device, auto, MODEL=MODEL, masked=False):
    """masked: diagnostic only. Blank the back-projection where the scanner image has no data."""
    from ct_pilot import load_model

    out = ROOT / "results" / (f"{MODEL}_rawonly" + ("_auto" if auto else "") + ("_masked" if masked else ""))
    out.mkdir(parents=True, exist_ok=True)
    teacher = load_model(device).requires_grad_(False).eval()
    model = load(ROOT / "checkpoints" / MODEL / f"fold{fold}.pt", device)
    ref = dict(np.load(ROOT / "results" / MODEL / f"fold{fold}.npz"))
    n = len(ref["z0"])
    res = {"patient": ref["patient"], "z0": ref["z0"], "fraction": ref["fraction"], "image_native": ref["image_full"]}
    for k in ("image_full", "image_low", "raw_full", "raw_low"):
        res[k] = np.full((n, v2.DIM), np.nan, np.float32)
        res[f"{k}_regions"] = np.full((n, v2.GRID * v2.GRID, v2.DIM), np.nan, np.float16)

    def put(key, i, s, r):
        res[key][i] = s.float().cpu().numpy()[0]
        res[f"{key}_regions"][i] = r.float().cpu().numpy()[0]

    for patient in dict.fromkeys(ref["patient"]):
        geo = RawGeometry(patient, *chosen_grid(patient, device, fit=fold)) if auto else RawGeometry(patient)
        scans = {"full": base.Scan(patient, "image", "full")}
        if (base.FULL / patient / "low_dose_images.json").exists():
            scans["low"] = base.Scan(patient, "image", "low")
        data = {d: np.load(rb.PAIR / patient / f"{d}_dose_projections.npy", mmap_mode="r") for d in ("full", "low")}
        for i in np.flatnonzero(ref["patient"] == patient):
            z0 = ref["z0"][i]
            for d in ("full", "low"):
                x = prepare(rb.backproject(geo, data[d], geo.slab_z(z0), device))
                if masked:
                    x = x * scanner_extent(geo, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    put(f"raw_{d}", i, *model(x, header(model, patient, device)))
                if d in scans:
                    put(f"image_{d}", i, *v1.teach(teacher, scanner_on_grid(geo, scans[d], z0, device)))
        print(fold, patient, geo.vendor, flush=True)
    np.savez_compressed(out / f"fold{fold}.npz", **res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["encode", "validate", "survey"])
    p.add_argument("patient", nargs="?")
    p.add_argument("--dose", choices=["full", "low"], default="full")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / RELEASE / "all.pt")
    p.add_argument("--thickness", type=float, default=1.25, help="slice thickness to form, mm (abdomen protocol: 5)")
    p.add_argument("--spacing", type=float, default=1.0, help="slice spacing to form, mm (abdomen protocol: 3)")
    p.add_argument("--denoiser", type=Path, default=ROOT / "checkpoints" / DENOISER / "fold-1.pt")
    p.add_argument("--no-denoise", action="store_true", help="skip the measurement denoiser (for encoders trained without it)")
    p.add_argument("--output", type=Path)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--model", default=MODEL, help="results/checkpoints folder of the model to validate")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--masked", action="store_true", help="diagnostic: blank raw data outside the scanner image")
    p.add_argument("--auto", action="store_true", help="choose the field of view from the body outline (see module text)")
    a = p.parse_args()
    if a.mode == "survey":
        survey(a.device)
    elif a.mode == "validate":
        validate(a.fold, a.device, a.auto, a.model, a.masked)
    else:
        dn = None
        if not a.no_denoise:
            import train_sinogram_denoiser as sd

            dn = sd.Denoiser().to(a.device)
            dn.load_state_dict(torch.load(a.denoiser, map_location=a.device, weights_only=True))
            dn.eval()
        r = encode(a.patient, a.dose, load(a.checkpoint, a.device), a.device, auto=a.auto, thickness=a.thickness, spacing=a.spacing,
                   denoiser=dn)  # fmt: skip
        np.savez_compressed(a.output, **r)
        print(a.patient, a.dose, r["slab"].shape, "->", a.output)
