"""Build waveform tensors for spirometry pretraining and downstream transfer."""

import argparse
import hashlib
import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from prepare_copd_curves import RAW, SHA256, cpu_budget
from prepare_nhanes_copd import CYCLES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/spiro_pretraining_v1"
OLD = ROOT / "data/raw/public/nhanes3_spiro/nh3spiro.zip"
URL = "https://wwwn.cdc.gov/nchs/data/nhanes3/9a/nh3spiro.zip"
OLD_SHA = "22cd7bb3f145f9460a9ae6760cc2dbfd2f5e75f678442b2654fec48b6762cf21"
TIME = np.expm1(np.linspace(0, np.log1p(8), 128))
FRACTION = np.linspace(0.005, 0.995, 128)
FEATURES = [
    "time_to_peak_s",
    "seconds_to_90pct",
    "tail_75_to_95_s",
    "concavity_50",
    "concavity_75",
    "volume_after_3s_fraction",
    "expiratory_centroid_s",
    "flow_peak_l_s",
    "expired_volume_l",
]


def waveform(delta, factor):
    """Use only the expiratory interval, truncate to the common 100-Hz support."""
    delta = np.asarray(delta[:1525], dtype=float)
    if len(delta) < 50 or not np.isfinite(delta).all() or not 1 <= factor <= 1.35:
        return None
    flow = np.convolve(delta * factor * 0.1, np.ones(5) / 5, mode="same")
    peak = np.argmax(flow)
    volume = np.r_[0.0, np.cumsum(delta * factor / 1000)]
    foot = np.argmin(volume[: peak + 1])
    if flow[peak] < 0.2:
        return None
    start = int(
        np.clip(
            round(peak - 100 * (volume[peak] - volume[foot]) / flow[peak]), foot, peak
        )
    )
    end = start + np.argmax(volume[start:])
    if end < peak + 10:
        return None
    v = np.maximum.accumulate(volume[start : end + 1] - volume[start])
    if not 0.15 < v[-1] < 12:
        return None
    frac = v / v[-1]
    f = np.maximum(np.r_[flow, flow[-1]][start : end + 1], 0)
    time = np.arange(len(v)) * 0.01
    
    u, idx = np.unique(frac, return_index=True)
    fv = np.interp(FRACTION, u, f[idx])
    ft = np.interp(TIME, time, f, right=0)
    vt = np.interp(TIME, time, v)
    q50, q75 = np.interp([0.5, 0.75], u, f[idx]) / flow[peak]
    t75, t90, t95 = np.interp([0.75, 0.90, 0.95], u, time[idx])
    feature = [
        (peak - start) * 0.01,
        t90,
        t95 - t75,
        0.5 - q50,
        0.25 - q75,
        1 - np.interp(3, time, frac),
        np.dot(time[1:], np.diff(frac)),
        flow[peak],
        v[-1],
    ]
    return np.stack([ft / 8, vt / 4, fv / 8]).astype("float32"), np.asarray(
        feature, "float32"
    )


def old_batch(lines):
    output = []
    for line in lines:
        a = np.fromstring(line.decode("ascii"), sep=",")
        if len(a) < 70 or not np.isfinite(a).all():
            continue
        pid, cq, tq, extra, temp, pressure = a[[0, 4, 5, 6, 7, 8]]
        if (
            int(cq) & 5
            or int(tq) % 100 >= 10
            or extra
            or not (5 <= temp <= 45 and 550 <= pressure <= 800)
        ):
            continue
        vapor = 10 ** (8.07131 - 1730.63 / (233.426 + temp))
        factor = (310.15 / (273.15 + temp)) * (pressure - vapor) / (pressure - 47)
        
        
        rec = waveform(a[17:], factor)
        if rec:
            output.append((int(pid), *rec, float(a[9]) / 1000))
    return output


def modern_batch(rows):
    output = []
    for pid, raw, n, factor in rows:
        arr = np.fromstring(raw, sep=",")
        if arr.size != n:
            raise ValueError("Invalid sample count")
        rec = waveform(arr, factor)
        if rec:
            output.append((int(pid), *rec, 0.0))
    return output


def write_bank(name, results, source):
    records = [r for group in results for r in group]
    ids, x, features, reported = zip(*records, strict=True)
    ids = np.array(ids, dtype="int32")
    x = np.stack(x)
    features = np.stack(features)
    order = np.argsort(ids, kind="stable")
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids[order], x=x[order], features=features[order])
    tmp.replace(path)
    receipt = {
        "participants": len(np.unique(ids)),
        "curves": len(ids),
        "source_sha256": source,
        "bank_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    if name == "nhanes3":
        r = np.array(reported)
        ok = (r > 0.15) & (r < 12)
        receipt["volume_qc"] = {
            "curves": int(ok.sum()),
            "correlation_to_reported_fvc": float(
                np.corrcoef(features[ok, -1], r[ok])[0, 1]
            ),
            "median_abs_difference_l": float(np.median(abs(features[ok, -1] - r[ok]))),
        }
    (DATA / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(name, receipt, flush=True)


def prepare(workers):
    if not OLD.exists():
        resp = requests.get(URL, timeout=(20, 120))
        resp.raise_for_status()
        if hashlib.sha256(resp.content).hexdigest() != OLD_SHA:
            raise ValueError("Unexpected CDC archive")
        OLD.parent.mkdir(parents=True, exist_ok=True)
        tmp = OLD.with_suffix(".part")
        tmp.write_bytes(resp.content)
        tmp.replace(OLD)
    if hashlib.sha256(OLD.read_bytes()).hexdigest() != OLD_SHA:
        raise ValueError("NHANES III checksum mismatch")
    with ProcessPoolExecutor(workers) as pool:
        
        with subprocess.Popen(
            ["unzip", "-p", str(OLD), "NH3SPIRO.CSV"], stdout=subprocess.PIPE
        ) as proc:
            out = list(pool.map(old_batch, batched(proc.stdout, 256)))
            if proc.wait() != 0:
                raise ValueError("NHANES III decompression failed")
        write_bank("nhanes3", out, OLD_SHA)
        del out
        for cycle in CYCLES:
            s = cycle["suffix"]
            path = RAW / f"SPXRAW_{s}.zip"
            if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[s]:
                raise ValueError("Modern archive checksum mismatch")
            with ZipFile(path) as z:
                df = pd.read_sas(
                    io.BytesIO(z.read(f"spxraw_{s.lower()}.sas7bdat")),
                    format="sas7bdat",
                    encoding="ascii",
                )
            pre = df.loc[(df.SPATTYPE == "Pre") & (df.SPAACC == "Y")]
            rows = pre[["SEQN", "SPXRAW", "SPXPTS", "SPAFACT"]].itertuples(
                index=False, name=None
            )
            write_bank(s, pool.map(modern_batch, batched(rows, 256)), SHA256[s])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=cpu_budget())
    prepare(parser.parse_args().workers)
