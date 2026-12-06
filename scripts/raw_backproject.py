'Analytic back-projection of helical detector measurements onto a patient grid.'

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/processed/ctpd_full_v1"
PAIR = ROOT / "data/processed/ctpd_pairs_v1"
OUT = ROOT / "data/processed/ctpd_backprojected_v1"
FINE = ROOT / "data/processed/ctpd_backprojected_512_v1"
SIZE = 256  


class Geometry:
    def __init__(self, patient, size=SIZE):
        f = json.loads((FULL / patient / "full_dose_projections.json").read_text())
        p = json.loads((PAIR / patient / "full_dose_projections.json").read_text())
        im = json.loads((FULL / patient / "full_dose_images.json").read_text())
        v = np.load(FULL / patient / "full_dose_projections.views.npz")
        g = np.load(PAIR / patient / "full_dose_projections.npz")
        self.patient, self.vendor = patient, p["manufacturer"].upper()[:2]
        self.head_first = f["position"].upper().startswith("HF")
        self.sid = float(np.mean(v["radius_mm"] + v["shift_radius_mm"]))
        self.sdd = f["source_detector_mm"]
        self.dgamma = f["column_spacing_mm"] / self.sdd
        self.drow = f["row_spacing_mm"]
        self.c0, self.r0 = f["central_element"][0] - 1, f["central_element"][1] - 1  
        self.rows, self.cols = f["detector_rows"], f["detector_columns"]
        self.mu = float(f["water_mu_per_mm"])
        self.n = round(p["groups_per_rotation"])
        self.angle, self.z = g["angle_rad"].astype(np.float64), g["z_mm"].astype(np.float64)
        self.image_z = np.array(im["z_mm"])
        self.thickness = float(im["thickness_mm"])
        ps = im["pixel_spacing_mm"][0] * 512 / size
        
        self.x = im["origin_mm"][0] + (np.arange(size) + 0.5) * ps - 0.5 * im["pixel_spacing_mm"][0]
        self.y = im["origin_mm"][1] + (np.arange(size) + 0.5) * ps - 0.5 * im["pixel_spacing_mm"][0]
        c = im.get("collection_center_mm") or [0.0, 0.0, 0.0]
        self.centre = (float(c[0]), float(c[1]))  



CONVENTION = {}


def convention(geo):
    """Calibrated on feet-first patients; head-first mirrors left-right and the table axis."""
    if not CONVENTION:
        CONVENTION.update(json.loads((OUT / "convention.json").read_text()))
    sa, quarter, sc, sr = CONVENTION[geo.vendor]
    return [-sa, quarter, -sc, -sr] if geo.head_first else [sa, quarter, sc, sr]


def ramp(geo, device):
    """Equiangular fan-beam ramp kernel (Kak and Slaney), including the column step."""
    n = torch.arange(-(geo.cols - 1), geo.cols, device=device, dtype=torch.float64)
    k = torch.zeros_like(n)
    odd = (n.abs() % 2) == 1
    k[odd] = -1 / (2 * math.pi**2 * torch.sin(n[odd] * geo.dgamma) ** 2)
    k[n == 0] = 1 / (8 * geo.dgamma**2)
    return (k * geo.dgamma).float()


def filtered(geo, views, kernel):
    """views: (V, rows, cols) line integrals -> ramp-filtered, cosine-weighted."""
    gamma = (torch.arange(geo.cols, device=views.device) - geo.c0) * geo.dgamma
    x = views.float() * (geo.sid * torch.cos(gamma))
    y = F.conv1d(x.reshape(-1, 1, geo.cols), kernel[None, None], padding=geo.cols - 1)
    return y.reshape(views.shape)


@torch.no_grad()
def backproject(geo, data, zs, device, conv=None, dxy=(0.0, 0.0), half=None):
    'data: array (V, rows, cols) of line integrals. Returns HU, (len(zs), SIZE, SIZE).'
    sa, quarter, sc, sr = conv or convention(geo)
    kernel = ramp(geo, device)
    x = torch.tensor(geo.x - geo.centre[0] - dxy[0], device=device, dtype=torch.float32)
    y = torch.tensor(geo.y - geo.centre[1] - dxy[1], device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out = torch.zeros(len(zs), len(y), len(x), device=device)
    for k, z in enumerate(zs):
        c = int(np.abs(geo.z - z).argmin())
        a = min(max(c - geo.n // 2, 0), len(geo.z) - geo.n)
        pick = slice(a, a + geo.n) if half is None else slice(a + (a + half) % 2, a + geo.n, 2)
        q = filtered(geo, torch.from_numpy(np.ascontiguousarray(data[pick])).to(device), kernel)
        beta = torch.tensor(sa * geo.angle[pick] + quarter * math.pi / 2, device=device, dtype=torch.float32)
        dz = torch.tensor(z - geo.z[pick], device=device, dtype=torch.float32)
        ux, uy = -torch.sin(beta)[:, None, None], torch.cos(beta)[:, None, None]  
        along = geo.sid - (xx * ux + yy * uy)
        across = xx * uy - yy * ux
        dist2 = along**2 + across**2
        col = geo.c0 + sc * torch.atan2(across, along) / geo.dgamma
        row = geo.r0 + sr * dz[:, None, None] * geo.sdd / dist2.sqrt() / geo.drow
        grid = torch.stack([2 * col / (geo.cols - 1) - 1, 2 * row.clamp(0, geo.rows - 1) / (geo.rows - 1) - 1], -1)
        s = F.grid_sample(q[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
        out[k] = (s / dist2).sum(0) * (2 * math.pi / len(beta))
    return 1000 * (out / geo.mu - 1)


def thick(geo, data, zs, device, **kw):
    """Back-projection averaged over the scanner's slice thickness (thin sub-slices about 1.5 mm apart)."""
    n = max(1, round(geo.thickness / 1.5))
    offsets = (np.arange(n) - (n - 1) / 2) * geo.thickness / n
    return sum(backproject(geo, data, np.asarray(zs) + o, device, **kw) for o in offsets) / n


def sparse(geo, k):
    """The same acquisition with only every k-th view (pass data[::k] with it)."""
    import copy

    g = copy.copy(geo)
    g.angle, g.z, g.n = geo.angle[::k], geo.z[::k], geo.n // k
    return g


def reference(geo, zs):
    """Scanner images at the same slices, half resolution, HU."""
    im = np.load(FULL / geo.patient / "full_dose_images.npy", mmap_mode="r")
    idx = [int(np.abs(geo.image_z - z).argmin()) for z in zs]
    x = torch.from_numpy(np.stack([im[i] for i in idx]).astype(np.float32)).clamp(-1024, 3000)
    return F.avg_pool2d(x[:, None], 512 // SIZE)[:, 0]


def valid_slices(geo):
    """Image slices that have a full rotation of measurements around them."""
    return np.flatnonzero((geo.image_z >= geo.z.min()) & (geo.image_z <= geo.z.max()))


def calibrate(device):
    """Pick the convention whose back-projection best matches the scanner image."""
    OUT.mkdir(parents=True, exist_ok=True)
    result, report = {}, {}
    patients = sorted(p.parent.name for p in PAIR.glob("*/full_dose_projections.json"))
    for vendor in ("GE", "SI"):
        ps = [p for p in patients if Geometry(p).vendor == vendor and not Geometry(p).head_first][:3]
        score = {}
        for p in ps:
            geo = Geometry(p)
            data = np.load(PAIR / p / "full_dose_projections.npy", mmap_mode="r")
            v = valid_slices(geo)
            zs = geo.image_z[v[[len(v) // 3, 2 * len(v) // 3]]]
            ref = reference(geo, zs).to(device)
            for conv in itertools.product((1, -1), (0, 1, 2, 3), (1, -1), (1, -1)):
                r = backproject(geo, data, zs, device, conv).clamp(-1024, 3000)
                c = torch.corrcoef(torch.stack([r.flatten(), ref.flatten()]))[0, 1].item()
                score[conv] = score.get(conv, 0) + c / len(ps)
        best = sorted(score, key=score.get, reverse=True)
        result[vendor] = list(best[0])
        report[vendor] = {"patients": ps, "best": [[list(b), round(score[b], 4)] for b in best[:4]]}
        print(vendor, report[vendor], flush=True)
    (OUT / "convention.json").write_text(json.dumps(result) + "\n")
    (OUT / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")


def build_halves(device, part, parts):
    """Even-view and odd-view reconstructions, for the split-view encoder input."""
    for p in sorted(p.parent.name for p in PAIR.glob("*/full_dose_projections.json"))[part::parts]:
        geo = Geometry(p)
        zs = geo.image_z[valid_slices(geo)]
        for dose in ("full", "low"):
            path = OUT / p / f"{dose}_dose_halves.npy"
            if path.exists():
                continue
            data = np.load(PAIR / p / f"{dose}_dose_projections.npy", mmap_mode="r")
            r = torch.stack([torch.cat([backproject(geo, data, zs[i : i + 16], device, half=h) for i in range(0, len(zs), 16)])
                             for h in (0, 1)])  # fmt: skip
            np.save(path.with_suffix(".tmp.npy"), r.clamp(-4000, 8000).round().short().cpu().numpy())
            path.with_suffix(".tmp.npy").replace(path)
        print(p, geo.vendor, len(zs), flush=True)


def build_fine(device, part, parts):
    """Both doses on the scanner's full 512 x 512 grid, for the raw-to-image network."""
    for p in sorted(p.parent.name for p in PAIR.glob("*/full_dose_projections.json"))[part::parts]:
        if not (OUT / p / "meta.json").exists():
            continue
        geo = Geometry(p, 512)
        zs = geo.image_z[valid_slices(geo)]
        for dose in ("full", "low"):
            path = FINE / p / f"{dose}_dose.npy"
            if path.exists() or not (PAIR / p / f"{dose}_dose_projections.json").exists():
                continue
            data = np.load(PAIR / p / f"{dose}_dose_projections.npy", mmap_mode="r")
            r = torch.cat([thick(geo, data, zs[i : i + 8], device) for i in range(0, len(zs), 8)])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_suffix(".tmp.npy"), r.clamp(-2000, 6000).round().short().cpu().numpy())
            path.with_suffix(".tmp.npy").replace(path)
        print(p, geo.vendor, len(zs), flush=True)


def build(device, part, parts):
    patients = sorted(p.parent.name for p in PAIR.glob("*/full_dose_projections.json"))[part::parts]
    for p in patients:
        geo = Geometry(p)
        v = valid_slices(geo)
        zs = geo.image_z[v]
        meta = {"patient": p, "slices": v.tolist(), "z_mm": zs.tolist(), "convention": convention(geo)}
        for dose in ("full", "low"):
            path = OUT / p / f"{dose}_dose.npy"
            if path.exists() or not (PAIR / p / f"{dose}_dose_projections.json").exists():
                continue
            data = np.load(PAIR / p / f"{dose}_dose_projections.npy", mmap_mode="r")
            if len(data) != len(geo.z):  
                print(p, dose, "skipped: view count differs from the routine-dose scan", flush=True)
                continue
            r = torch.cat([thick(geo, data, zs[i : i + 16], device) for i in range(0, len(zs), 16)])
            if dose == "full":
                ref = reference(geo, zs).to(device)
                body = ref > -500
                e = (r.clamp(-1024, 3000) - ref)[body]
                meta["agreement_with_scanner_image"] = {
                    "correlation": torch.corrcoef(torch.stack([r.clamp(-1024, 3000).flatten(), ref.flatten()]))[0, 1].item(),
                    "body_bias_hu": e.mean().item(), "body_rmse_hu": e.pow(2).mean().sqrt().item()}  # fmt: skip
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_suffix(".tmp.npy"), r.clamp(-2000, 6000).round().short().cpu().numpy())
            path.with_suffix(".tmp.npy").replace(path)
        if "agreement_with_scanner_image" in meta:
            (OUT / p / "meta.json").write_text(json.dumps(meta) + "\n")
            print(p, geo.vendor, len(zs), {k: round(x, 3) for k, x in meta["agreement_with_scanner_image"].items()}, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["calibrate", "build", "halves", "fine"])
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    a = a.parse_args()
    {"calibrate": lambda: calibrate(a.device), "build": lambda: build(a.device, a.part, a.parts),
     "halves": lambda: build_halves(a.device, a.part, a.parts), "fine": lambda: build_fine(a.device, a.part, a.parts)}[a.mode]()
    sys.exit(0)
