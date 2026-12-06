"""Acquire the CDC curve releases and summarize acceptable baseline maneuvers."""

import argparse
import hashlib
import io
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from prepare_nhanes_copd import CYCLES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/nhanes_curves"
BANK = ROOT / "data/processed/nhanes_curves"
SHA256 = {
    "E": "190f2e8bfc82f0b5a3bf7ba1277cdab34a9ea3fea3b8be5ca8a9ecee8c957a2e",
    "F": "e266b2a1d3ad7cb705f2560851e42560381c5f4697f626d1ce78170c5cb4d706",
    "G": "e10fda23ead8cb7efcbc6169b03f4ecc1b952de7c2cf380f84cadcc290f7b3ae",
}
FRACTIONS = (0.25, 0.50, 0.75, 0.85, 0.90)
TIMES = (0.5, 1, 2, 3, 6)
SHAPE = (
    [f"flow_at_{int(q * 100)}pct" for q in FRACTIONS]
    + [f"fraction_at_{sec:g}s" for sec in TIMES]
    + ["area_under_flow_volume"]
)
CURVE_COLUMNS = ["curve_volume_l", "curve_peak_l_s", *SHAPE, "ratio_1s_iqr"]


def cpu_budget():
    """CPU allocation can be smaller than the process affinity on this runner."""
    affinity = len(os.sched_getaffinity(0))
    v2 = Path("/sys/fs/cgroup/cpu.max")
    v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if v2.is_file():
        quota, period = v2.read_text().split()
        if quota != "max":
            return min(affinity, max(1, int(quota) // int(period)))
    elif v1.is_file() and int(v1.read_text()) > 0:
        period = int(v1.with_name("cpu.cfs_period_us").read_text())
        return min(affinity, max(1, int(v1.read_text()) // period))
    return affinity


def shape_features(raw, points, factor):
    
    
    delta = np.fromstring(raw, sep=",", dtype=np.float64)
    if delta.size != points or not np.isfinite(delta).all() or not 1 <= factor <= 1.3:
        raise ValueError("Unexpected CDC sample count or BTPS factor")
    if len(delta) < 50:
        return None
    flow = np.convolve(delta * factor * 0.1, np.ones(5) / 5, mode="same")
    peak = int(np.argmax(flow))
    if flow[peak] <= 0:
        return None
    vol = np.r_[0.0, np.cumsum(delta)] * factor / 1000
    
    
    foot = int(np.argmin(vol[: peak + 1]))
    onset = int(
        np.clip(round(peak - 100 * (vol[peak] - vol[foot]) / flow[peak]), foot, peak)
    )
    v = np.maximum.accumulate(vol[onset:] - vol[onset])
    if v[-1] <= 0:
        return None
    fraction = v / v[-1]
    f = np.r_[flow[onset:], flow[-1]] / flow[peak]
    positions = np.searchsorted(fraction, FRACTIONS)
    samples = np.minimum((np.asarray(TIMES) * 100).astype(int), len(fraction) - 1)
    return np.r_[
        v[-1], flow[peak], f[positions], fraction[samples], np.trapezoid(f, fraction)
    ]


def summarize_group(item):
    seqn, maneuvers = item
    valid = [s for args in maneuvers if (s := shape_features(*args)) is not None]
    if not valid:
        return None
    vectors = np.stack(valid)
    i = 2 + len(FRACTIONS) + TIMES.index(1)
    iqr = np.subtract(*np.percentile(vectors[:, i], [75, 25]))
    return [int(seqn), *np.median(vectors, axis=0), iqr]


def prepare(cycle, workers):
    suffix = cycle["suffix"]
    name = f"SPXRAW_{suffix}.zip"
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle['year']}/DataFiles/{name}"
        resp = requests.get(url, timeout=(20, 120))
        resp.raise_for_status()
        if hashlib.sha256(resp.content).hexdigest() != SHA256[suffix]:
            raise ValueError(f"Unexpected download for {name}")
        with tempfile.NamedTemporaryFile(dir=RAW, delete=False) as tmp:
            tmp.write(resp.content)
        os.replace(tmp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[suffix]:
        raise ValueError(f"Unexpected archive for {name}")
    with ZipFile(path) as z:
        with io.BytesIO(z.read(f"spxraw_{suffix.lower()}.sas7bdat")) as src:
            frame = pd.read_sas(src, format="sas7bdat", encoding="ascii")
    pre = frame.loc[(frame.SPATTYPE == "Pre") & (frame.SPAACC == "Y")]
    if pre.duplicated(["SEQN", "SPAMANU"]).any():
        raise ValueError("Duplicate pre-BD maneuver")
    cols = ["SPXRAW", "SPXPTS", "SPAFACT"]
    groups = (
        (seqn, list(rows[cols].itertuples(index=False, name=None)))
        for seqn, rows in pre.groupby("SEQN", sort=True)
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [
            row
            for row in pool.map(summarize_group, groups, chunksize=20)
            if row is not None
        ]
    bank = pd.DataFrame(rows, columns=["source_seqn", *CURVE_COLUMNS])
    bank.insert(
        0,
        "patient_id",
        "NHANES_"
        + cycle["cycle"].replace("-", "_")
        + "_"
        + bank.source_seqn.astype(str),
    )
    BANK.mkdir(parents=True, exist_ok=True)
    bank.to_csv(BANK / f"{cycle['split']}.csv", index=False)
    print(
        name,
        len(frame),
        "maneuvers,",
        len(pre),
        "acceptable pre,",
        len(bank),
        "participants",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=cpu_budget())
    args = parser.parse_args()
    for cycle in CYCLES:
        prepare(cycle, args.workers)
