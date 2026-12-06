'ACR CT accreditation phantom (TCIA LDCT-and-Projection-data, Siemens): an unseen-object check of the geometry.'

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_projection_full as cv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/ldct_projection/acr_phantom/series.zip"
OUT = ROOT / "data/processed/acr_phantom"
GROUP = 4  


def convert_projections(archive, out, position="HFS"):
    out.mkdir(parents=True, exist_ok=True)
    meta = cv.projections(archive, out / "proj_stored")
    stored = np.load(out / "proj_stored.tmp.npy", mmap_mode="r")
    v = np.load(out / "proj_stored.views.npz")
    li = stored.astype(np.float32) * v["slope"][:, None, None].astype(np.float32) + v["intercept"][:, None, None].astype(np.float32)
    n = len(li) // GROUP * GROUP
    proj = li[:n].reshape(-1, GROUP, *li.shape[1:]).mean(1)
    ang = np.unwrap(v["angle_rad"][:n].astype(np.float64)).reshape(-1, GROUP).mean(1)
    z = v["z_mm"][:n].astype(np.float64).reshape(-1, GROUP).mean(1)
    sid = (v["radius_mm"] + v["shift_radius_mm"])[:n].astype(np.float64).reshape(-1, GROUP).mean(1)
    np.save(out / "proj_full.npy", proj.astype(np.float16))
    np.savez(out / "views.npz", angle_rad=ang, z_mm=z, source_isocenter_mm=sid)
    geo = {"manufacturer": "SIEMENS", "source_detector_mm": meta["source_detector_mm"], "column_spacing_mm": meta["column_spacing_mm"],
           "row_spacing_mm": meta["row_spacing_mm"], "central_element": meta["central_element"], "detector_rows": meta["detector_rows"],
           "detector_columns": meta["detector_columns"], "water_mu_per_mm": float(meta["water_mu_per_mm"]),
           "stored_views_per_rotation": meta["views_per_rotation"] / GROUP, "patient_position": meta["position"] or position,
           "kvp": meta["kvp"], "flying_focal_spot": meta["flying_focal_spot"]}  # fmt: skip
    (out / "geometry.json").write_text(json.dumps(geo, indent=1) + "\n")
    (out / "proj_stored.tmp.npy").unlink()
    return z, geo


def convert():
    z, geo = convert_projections(RAW, OUT)
    zs = np.arange(z.min() + 20, z.max() - 20, 2.0)
    (OUT / "image.json").write_text(json.dumps({"z_mm": zs.tolist(), "pixel_spacing_mm": [250 / 512] * 2,
                                                 "origin_mm": [-125 + 125 / 512, -125 + 125 / 512], "thickness_mm": 2.0,
                                                 "rows": 512, "columns": 512}) + "\n")  # fmt: skip
    print(json.dumps({k: geo[k] for k in ("detector_rows", "detector_columns", "stored_views_per_rotation", "patient_position", "kvp")}),
          "views", len(z), "z", round(float(z.min()), 1), round(float(z.max()), 1), flush=True)


def reconstruct(device):
    sys.path.insert(0, str(ROOT / "release/proj2rep"))
    from proj2rep.data import Case
    from proj2rep.geometry import Conventions, Geometry, reconstruct as recon

    case = Case(OUT.parent, OUT.name, {"manufacturer": "SIEMENS"})
    geo = Geometry(case)
    conv = Conventions(ROOT / "data/processed/acr_phantom_convention.json")
    vol = recon(geo, case.array("proj_full"), geo.image_z, device, conv(geo)).cpu().numpy()
    np.save(OUT / "recon_bp256.npy", vol.astype(np.int16))
    yy, xx = np.meshgrid(geo.y, geo.x, indexing="ij")
    r = np.hypot(xx, yy)
    rows = []
    for z, s in zip(geo.image_z, vol, strict=True):
        body, air = s[r < 80], s[(r > 110) & (r < 120)]
        hist, edges = np.histogram(s[r < 95], bins=np.arange(-1100, 1200, 25))
        peaks = [float(edges[i] + 12.5) for i in np.argsort(hist)[::-1][:6]]
        rows.append({"z_mm": round(float(z), 1), "body_median": float(np.median(body)), "body_sd": float(body.std()),
                     "air_median": float(np.median(air)), "histogram_peaks": sorted(peaks)})  # fmt: skip
    (OUT / "recon_stats.json").write_text(json.dumps(rows, indent=1) + "\n")
    for row in rows[:: max(1, len(rows) // 12)]:
        print(row, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "convert":
        convert()
    else:
        conv_file = ROOT / "data/processed/acr_phantom_convention.json"
        conv_file.write_text(json.dumps({"SIEMENS": json.loads((ROOT / "data/processed/ctpd_backprojected_v1/convention.json").read_text())["SI"]}) + "\n")
        reconstruct(torch.device(sys.argv[2] if len(sys.argv) > 2 else "cuda:0"))
