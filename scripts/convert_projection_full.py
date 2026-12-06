'Convert verified TCIA chest ZIPs to arrays, losslessly, as they arrive.'

import argparse
import io
import json
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/ctpd_full"
OUT = ROOT / "data/processed/ctpd_full_v1"
LOG = ROOT / "logs/ctpd_full_download.log"
CREATORS = ("CtProjectionData-MayoClinc-v1", "CT IMG ACQUISITION")  

VIEW = {
    (0x7031, 0x01): ("angle_rad", "f"), (0x7031, 0x02): ("z_mm", "f"),
    (0x7031, 0x03): ("radius_mm", "f"), (0x7033, 0x0B): ("shift_angle_rad", "f"),
    (0x7033, 0x0C): ("shift_z_mm", "f"), (0x7033, 0x0D): ("shift_radius_mm", "f"),
}  # fmt: skip
SCAN = {
    (0x7029, 0x02): ("column_spacing_mm", "f"), (0x7029, 0x06): ("row_spacing_mm", "f"),
    (0x7029, 0x0B): ("detector_shape", None), (0x7029, 0x10): ("detector_rows", "H"),
    (0x7029, 0x11): ("detector_columns", "H"), (0x7031, 0x31): ("source_detector_mm", "f"),
    (0x7031, 0x33): ("central_element", "2f"), (0x7033, 0x0E): ("flying_focal_spot", None),
    (0x7033, 0x13): ("views_per_rotation", "H"), (0x7037, 0x09): ("scan_type", None),
    (0x7037, 0x0A): ("geometry", None), (0x7041, 0x01): ("water_mu_per_mm", None),
}  # fmt: skip


def private(d, key, fmt):
    """Private element by fixed tag; both vendors reserve block 0x10."""
    creators = d.private_creators(key[0])
    if creators and creators[0] not in CREATORS:
        raise ValueError(f"Unknown private creator {creators}")
    tag = (key[0], 0x1000 + key[1])
    if tag not in d:
        return None
    v = d[tag].value
    if not isinstance(v, bytes):
        return v
    if fmt is None:
        return v.decode("ascii").strip(" \0")
    v = struct.unpack("<" + fmt, v)
    return v[0] if len(v) == 1 else list(v)


def members(path):
    with ZipFile(path) as z:
        for n in z.namelist():
            if n.lower().endswith((".dcm", ".ima")) and not n.startswith("__MACOSX/"):
                yield pydicom.dcmread(io.BytesIO(z.read(n)))


def projections(src, dst):
    rows, stored, scan = [], [], None
    for d in members(src):
        a = d.pixel_array
        if scan is None:
            scan = {name: private(d, key, fmt) for key, (name, fmt) in SCAN.items()}
            scan |= {"kvp": float(d.KVP), "pitch": float(d.get("SpiralPitchFactor", np.nan)),
                     "position": str(d.get("PatientPosition", "")), "series": str(d.SeriesInstanceUID),
                     "sex": str(d.get("PatientSex", "")), "age": str(d.get("PatientAge", ""))}  # fmt: skip
        if a.dtype != np.uint16 or a.shape != (scan["detector_columns"], scan["detector_rows"]):
            raise ValueError(f"{src}: unexpected detector layout {a.shape}")
        stored.append(a.T)  
        rows.append([int(d.InstanceNumber), float(d.RescaleSlope), float(d.RescaleIntercept),
                     float(d.get("XRayTubeCurrent", np.nan))]
                    + [private(d, key, fmt) for key, (_, fmt) in VIEW.items()])  # fmt: skip
    rows = np.array(rows, float)
    order = np.argsort(rows[:, 0])
    if len(np.unique(rows[:, 0])) != len(rows):
        raise ValueError(f"{src}: repeated views")
    rows = rows[order]
    np.save(dst.with_suffix(".tmp.npy"), np.stack(stored)[order])
    names = ["instance", "slope", "intercept", "tube_current_ma"] + [n for n, _ in VIEW.values()]
    np.savez(dst.with_suffix(".views.npz"), **{n: rows[:, i].astype("float64" if i < 3 else "float32") for i, n in enumerate(names)})
    return scan | {"shape": [len(rows), scan["detector_rows"], scan["detector_columns"]],
                   "z_first_mm": rows[0, 5], "z_last_mm": rows[-1, 5]}  # fmt: skip


def images(src, dst):
    slices, first = [], None
    for d in members(src):
        first = first or d
        hu = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
        if not np.array_equal(hu, np.round(hu)) or np.abs(hu).max() > 32767:
            raise ValueError(f"{src}: HU not representable as int16")
        slices.append((float(d.ImagePositionPatient[2]), int(d.InstanceNumber), hu.astype(np.int16)))
    slices.sort(key=lambda s: s[0])
    np.save(dst.with_suffix(".tmp.npy"), np.stack([s[2] for s in slices]))
    d = first
    return {
        "shape": [len(slices), int(d.Rows), int(d.Columns)], "series": str(d.SeriesInstanceUID),
        "z_mm": [s[0] for s in slices], "instance": [s[1] for s in slices],
        "pixel_spacing_mm": [float(v) for v in d.PixelSpacing], "thickness_mm": float(d.SliceThickness),
        "origin_mm": [float(v) for v in d.ImagePositionPatient[:2]], "kernel": str(d.get("ConvolutionKernel", "")),
        "model": str(d.get("ManufacturerModelName", "")), "position": str(d.get("PatientPosition", "")),
        "collection_center_mm": [float(v) for v in d.get("DataCollectionCenterPatient", [])],
        "table_feed_per_rotation_mm": float(d.get("TableFeedPerRotation", np.nan)),
        "tube_current_ma": float(d.get("XRayTubeCurrent", np.nan)), "exposure_mas": float(d.get("Exposure", np.nan)),
    }  # fmt: skip


def convert(receipt):
    r = json.loads(Path(receipt).read_text())
    dst = OUT / r["patient"] / r["kind"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    meta = (projections if "projections" in r["kind"] else images)(Path(receipt).with_suffix(".zip"), dst)
    if meta["shape"][0] != r["members"]:
        raise ValueError(f"{receipt}: member count changed")
    dst.with_suffix(".tmp.npy").replace(dst.with_suffix(".npy"))
    out = {"patient": r["patient"], "kind": r["kind"], "manufacturer": r["manufacturer"]} | meta
    dst.with_suffix(".json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    return r["patient"], r["kind"], meta["shape"], round(time.time() - start)


def pending():
    return [
        p for p in sorted(RAW.glob("*/*_dose_*.json"))
        if not (OUT / p.parent.name / p.name).exists()
    ]  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--log", type=Path, default=LOG, help="download log to watch for completion")
    a = p.parse_args()
    failed = set()
    with ProcessPoolExecutor(a.workers) as pool:
        while True:
            finished = a.log.exists() and "\ncomplete" in a.log.read_text()
            todo = [x for x in pending() if x not in failed]
            jobs = {pool.submit(convert, x): x for x in todo}
            for job in as_completed(jobs):
                try:
                    print(time.strftime("%H:%M:%S"), *job.result(), flush=True)
                except Exception as error:  # noqa: BLE001
                    failed.add(jobs[job])
                    print("FAILED", jobs[job], repr(error)[:300], flush=True)
            if not a.watch or (finished and not todo):
                break
            time.sleep(60)
    print("converted", len(list(OUT.glob("*/*_dose_*.json"))), "failed", len(failed), flush=True)
