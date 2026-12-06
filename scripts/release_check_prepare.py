"Check of the public package (release/proj2rep) on the study data: write the study cohort in the package's data layout."

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_vs_image as base  # noqa: E402
from train_sinogram_denoiser import SUPPLIED  # noqa: E402

ROOT = base.ROOT
FULL, PAIR = base.FULL, base.PAIR
OUT = ROOT / "data/processed/proj2rep_release_check"


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def case(p, out):
    d = out / p
    d.mkdir(parents=True, exist_ok=True)
    f = json.loads((FULL / p / "full_dose_projections.json").read_text())
    g = json.loads((PAIR / p / "full_dose_projections.json").read_text())
    im = json.loads((FULL / p / "full_dose_images.json").read_text())
    v = np.load(FULL / p / "full_dose_projections.views.npz")
    a = np.load(PAIR / p / "full_dose_projections.npz")
    sid = float(np.mean(v["radius_mm"] + v["shift_radius_mm"]))
    np.savez(d / "views.npz", angle_rad=a["angle_rad"], z_mm=a["z_mm"], source_isocenter_mm=np.full(len(a["z_mm"]), sid))
    (d / "geometry.json").write_text(json.dumps({
        "manufacturer": f["manufacturer"].upper(), "source_detector_mm": f["source_detector_mm"],
        "column_spacing_mm": f["column_spacing_mm"], "row_spacing_mm": f["row_spacing_mm"],
        "central_element": f["central_element"], "detector_rows": f["detector_rows"], "detector_columns": f["detector_columns"],
        "water_mu_per_mm": float(f["water_mu_per_mm"]), "stored_views_per_rotation": g["groups_per_rotation"],
        "patient_position": f["position"]}, indent=1) + "\n")  # fmt: skip
    centre = im.get("collection_center_mm") or [0.0, 0.0]
    (d / "image.json").write_text(json.dumps({
        "z_mm": im["z_mm"], "pixel_spacing_mm": im["pixel_spacing_mm"], "origin_mm": im["origin_mm"][:2],
        "thickness_mm": im["thickness_mm"], "rows": im["shape"][1], "columns": im["shape"][2],
        "rotation_center_mm": [float(centre[0]), float(centre[1])]}) + "\n")  # fmt: skip
    link(PAIR / p / "full_dose_projections.npy", d / "proj_full.npy")
    link(FULL / p / "full_dose_images.npy", d / "image_full.npy")
    low = PAIR / p / "low_dose_projections.json"
    has_low = low.exists() and json.loads(low.read_text())["shape"] == g["shape"]
    if has_low:
        link(PAIR / p / "low_dose_projections.npy", d / "proj_low.npy")
    lim = FULL / p / "low_dose_images.json"
    if lim.exists() and json.loads(lim.read_text())["z_mm"] == im["z_mm"]:
        link(FULL / p / "low_dose_images.npy", d / "image_low.npy")
    return has_low


def data():
    out = OUT / "data"
    frame = pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True)
    rows = []
    for p, fold in zip(frame.patient, frame.fold):
        has_low = case(p, out)
        rows.append({"case_id": p, "region": {"C": "chest", "L": "abdomen"}[p[0]],
                     "low_dose_fraction": SUPPLIED[p[0]] if has_low else "", "fold": int(fold)})  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "cases.csv", index=False)
    print(len(rows), "cases ->", out)


def weights():
    """Study weights under the package's names: folds 0-4 and the all-data model as fold -1."""
    work = OUT / "work_study"
    for sub in ("encoder", "denoiser"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    for f in (0, 1, 2, 3, 4, -1):
        link(ROOT / "checkpoints/raw_encoder_v11" / ("all.pt" if f < 0 else f"fold{f}.pt"), work / "encoder" / f"fold{f}.pt")
        link(ROOT / "checkpoints/sinogram_denoiser_v3" / f"fold{f}.pt", work / "denoiser" / f"fold{f}.pt")
    conv = json.loads((ROOT / "data/processed/ctpd_backprojected_v1/convention.json").read_text())
    (work / "convention_study.json").write_text(json.dumps(conv) + "\n")
    print("weights ->", work)


if __name__ == "__main__":
    weights() if sys.argv[1:] == ["weights"] else data()
    shutil.rmtree(Path(__file__).resolve().parent / "__pycache__", ignore_errors=True)
