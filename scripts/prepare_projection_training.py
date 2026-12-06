"""Verify each source and cache native stored detector samples without spatial filtering."""

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pydicom
from pydicom.uid import RawDataStorage

from acquire_projection_training import RAW, ROOT, VIEWS
from ingest_ct_device import projection_info, sha

BANK = ROOT / "data/processed/ctpd_pretrain_v1"
RESULT = ROOT / "results/ctpd_pretrain_v1"
CHECKPOINT = ROOT / "checkpoints/ctpd_pretrain_v1"


def convert(item, raw=RAW, bank=BANK, expected_views=None):
    record, entries = item
    views = []
    scale = []
    angles = []
    instances = []
    states = set()
    for e in entries:
        payload = (raw / e["path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != e["sha256"]:
            raise ValueError("Source checksum mismatch")
        d = pydicom.dcmread(io.BytesIO(payload))
        if (
            str(d.SOPClassUID),
            str(d.PatientID),
            str(d.SeriesInstanceUID),
            str(d.SOPInstanceUID),
        ) != (str(RawDataStorage), record["patient"], record["series"], e["sop"]):
            raise ValueError("Mismatched raw series identity")
        info = projection_info(d)
        
        
        a = d.pixel_array
        if a.dtype != np.uint16 or a.shape != (
            info["detector_columns"],
            info["detector_rows"],
        ):
            raise ValueError("Unsupported detector layout")
        slope, offset = float(d.RescaleSlope), float(d.RescaleIntercept)
        phi = info["gantry_angle_rad"]
        if phi is None or not np.isfinite([slope, offset, phi]).all() or slope <= 0:
            raise ValueError("Missing or invalid geometry/scale")
        states.add(tuple(sorted(info["source_corrections"].items())))
        views.append(a.T)
        scale.append((slope, offset))
        angles.append(phi)
        instances.append(int(d.InstanceNumber))
    expected = VIEWS[record["split"]] if expected_views is None else expected_views
    if len(set(instances)) != len(views) or len(views) != expected:
        raise ValueError("Unexpected, missing or repeated views")
    path = bank / (record["patient"] + ".npz")
    tmp = path.with_suffix(".part.npz")
    np.savez(
        tmp,
        stored=np.stack(views),
        scale=np.array(scale, np.float32),
        angle=np.array(angles, np.float32),
        instance=instances,
    )
    tmp.replace(path)
    return {
        **record,
        "shape": [len(views), *views[0].shape],
        "source_corrections": [dict(s) for s in sorted(states)],
        "sha256": sha(path),
    }


def main():
    BANK.mkdir(parents=True, exist_ok=True)
    parts = json.loads((RAW / "partition.json").read_text())
    source = RAW / "receipt.json"
    files = json.loads(source.read_text())["files"]
    by_patient = {r["patient"]: [] for r in parts}
    for f in files:
        by_patient[f["path"].split("/")[0]].append(f)
    with ProcessPoolExecutor(20) as pool:
        rows = list(pool.map(convert, [(r, by_patient[r["patient"]]) for r in parts]))
    tmp = BANK / "manifest.tmp"
    tmp.write_text(
        json.dumps({"source_receipt": sha(source), "records": rows}, indent=2) + "\n"
    )
    tmp.replace(BANK / "manifest.json")


if __name__ == "__main__":
    main()
