'Prepare paired detector measurements and reconstructed images for one task.'

import argparse
import glob
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/processed/ctpd_full_v1"
OUT = ROOT / "data/processed/ctpd_pairs_v1"
CLINICAL = ROOT / "data/raw/public/ctpd_full/clinical"
GROUP = 4


def reduce(meta_path):
    meta = json.loads(Path(meta_path).read_text())
    src = Path(meta_path).with_suffix(".npy")
    image = json.loads((src.parent / "full_dose_images.json").read_text())
    views = np.load(src.with_suffix(".views.npz"))
    stored = np.load(src, mmap_mode="r")
    n = len(stored) // GROUP * GROUP
    out = np.empty((n // GROUP, *stored.shape[1:]), np.float16)
    slope, intercept = views["slope"][:n, None, None], views["intercept"][:n, None, None]
    for a in range(0, n, GROUP * 256):
        b = min(a + GROUP * 256, n)
        x = stored[a:b].astype(np.float32) * slope[a:b].astype(np.float32) + intercept[a:b].astype(np.float32)
        out[a // GROUP : b // GROUP] = x.reshape(-1, GROUP, *x.shape[1:]).mean(1)
    
    
    
    
    z = views["z_mm"][:n].astype(float)
    lo, hi = min(image["z_mm"]), max(image["z_mm"])
    sign = max((1, -1), key=lambda s: min(hi, (s * z).max()) - max(lo, (s * z).min()))
    z = (sign * z).reshape(-1, GROUP).mean(1)
    if min(hi, z.max()) - max(lo, z.min()) < 0.8 * (hi - lo):
        raise ValueError(f"{meta_path}: projections cover under 80% of the image range")
    angle = np.unwrap(views["angle_rad"][:n].astype(float)).reshape(-1, GROUP).mean(1)
    dst = OUT / meta["patient"] / meta["kind"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst.with_suffix(".tmp.npy"), out)
    dst.with_suffix(".tmp.npy").replace(dst.with_suffix(".npy"))
    np.savez(dst.with_suffix(".npz"), z_mm=z, angle_rad=angle)
    per_rotation = meta["views_per_rotation"] / GROUP
    receipt = {"patient": meta["patient"], "kind": meta["kind"], "manufacturer": meta["manufacturer"],
               "shape": list(out.shape), "z_sign": sign, "groups_per_rotation": per_rotation,
               "feed_per_rotation_mm": float(abs(z[-1] - z[0]) / (len(z) - 1) * per_rotation),
               "margin_mm": [lo - z.min(), z.max() - hi], "max_line_integral": float(out.max())}  # fmt: skip
    dst.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return meta["patient"], meta["kind"], receipt["shape"], sign, round(receipt["feed_per_rotation_mm"], 2)


def lesions():
    sheet = glob.glob(str(CLINICAL / "**/Chest_v12*.xlsx"), recursive=True)[0]
    d = pd.read_excel(sheet, header=1)
    loc = d["Location_(Pixel Coordinates)"].str.split(expand=True)  
    rows = []
    for (_, r), (_, p) in zip(d.iterrows(), loc.iterrows(), strict=True):
        m = json.loads((SRC / r.Case / "full_dose_images.json").read_text())
        if m["series"] != r.SeriesUID:
            raise ValueError(f"{r.Case}: label series differs from the downloaded images")
        dx = m["pixel_spacing_mm"][0]
        rows.append({
            "patient": r.Case, "lesion": int(r.Lesion_ID), "column": float(p[3]), "row": float(p[4]),
            "instance": int(float(p[5])), "z_mm": m["z_mm"][m["instance"].index(int(float(p[5])))],
            "radius_mm": float(p[1]) * dx, "side": {120: "right", 130: "left"}[int(r.Anatomic_Location)],
            "subsolid": int(str(r.Diagnosis).startswith("Subsolid")), "diagnosis": r.Diagnosis,
        })  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "lesions.csv", index=False)
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [x for x in sorted(SRC.glob("*/*_projections.json"))
            if not (OUT / x.parent.name / x.name).exists() and (x.parent / "full_dose_images.json").exists()]  # fmt: skip
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(reduce, x): x for x in todo}
        for job in as_completed(jobs):
            try:
                print(time.strftime("%H:%M:%S"), *job.result(), flush=True)
            except Exception as error:  # noqa: BLE001
                print("FAILED", jobs[job], repr(error)[:300], flush=True)
    if len(list(SRC.glob("*/full_dose_images.json"))) >= 99:
        print("lesions", lesions())
    print("prepared", len(list(OUT.glob("*/*_projections.json"))))
