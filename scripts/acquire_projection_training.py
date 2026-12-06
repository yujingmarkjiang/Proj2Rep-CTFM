"""Sample full-dose chest projection views from the public TCIA collection."""

import hashlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pydicom
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/ctpd_pretrain_v1"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
LOCAL = threading.local()
VIEWS = {"train": 192, "validation": 64, "test": 64}


def get(method, params):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(
            total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
        )
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    res = LOCAL.session.get(API + method, params=params, timeout=(15, 90))
    res.raise_for_status()
    return res


def key(value):
    return hashlib.sha256(("ctpd-2026-v1/" + value).encode()).hexdigest()


def candidates():
    path = RAW / "catalog.json"
    if not path.exists():
        data = get(
            "getSeries",
            {"Collection": "LDCT-and-Projection-data", "BodyPartExamined": "CHEST"},
        ).json()
        path.write_text(json.dumps(data))
    rows = [
        r
        for r in json.loads(path.read_text())
        if r["SeriesDescription"].lower() == "full dose projections"
    ]
    if len({r["PatientID"] for r in rows}) != len(rows):
        raise ValueError("Expected one full-dose series per person")
    meta = []
    for vendor in sorted({r["Manufacturer"] for r in rows}):
        group = sorted(
            (r for r in rows if r["Manufacturer"] == vendor),
            key=lambda r: key(r["PatientID"]),
        )
        for i, r in enumerate(group):
            meta.append(
                {
                    "patient": r["PatientID"],
                    "vendor": vendor,
                    "series": r["SeriesInstanceUID"],
                    "split": "test" if i < 10 else "validation" if i < 15 else "train",
                }
            )
    return meta


def select(r):
    folder = RAW / r["patient"]
    folder.mkdir(exist_ok=True)
    p = folder / "uids.json"
    n = VIEWS[r["split"]]
    if not p.exists() or len(json.loads(p.read_text())) != n:
        ids = get("getSOPInstanceUIDs", {"SeriesInstanceUID": r["series"]}).json()
        ids = sorted({row["SOPInstanceUID"] for row in ids}, key=key)[:n]
        if len(ids) != n:
            raise ValueError("Insufficient views")
        temp = p.with_suffix(".part")
        temp.write_text(json.dumps(ids))
        temp.replace(p)
    return [(r, i, uid) for i, uid in enumerate(json.loads(p.read_text()))]


def fetch(item, root=RAW):
    r, i, uid = item
    path = root / r["patient"] / f"{i:03d}.dcm"
    if path.exists():
        payload = path.read_bytes()
    else:
        payload = get(
            "getSingleImage", {"SeriesInstanceUID": r["series"], "SOPInstanceUID": uid}
        ).content
    d = pydicom.dcmread(io.BytesIO(payload))
    if (str(d.SOPInstanceUID), str(d.SeriesInstanceUID), str(d.PatientID)) != (
        uid,
        r["series"],
        r["patient"],
    ) or "PixelData" not in d:
        raise ValueError("Unexpected projection object")
    if not path.exists():
        tmp = path.with_suffix(".part")
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    return {
        "path": str(path.relative_to(root)),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sop": uid,
        "bytes": len(payload),
    }


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    records = candidates()
    (RAW / "partition.json").write_text(json.dumps(records, indent=2) + "\n")
    with ThreadPoolExecutor(12) as pool:
        groups = list(pool.map(select, records))
        items = [item for group in groups for item in group]
        files = []
        for row in pool.map(fetch, items):
            files.append(row)
            if len(files) % 256 == 0:
                print(len(files), "/", len(items), flush=True)
    tmp = RAW / "receipt.partial"
    tmp.write_text(
        json.dumps(
            {
                "doi": "10.7937/9npb-2637",
                "license": "CC BY 4.0",
                "views_per_patient": VIEWS,
                "files": files,
            }
        )
        + "\n"
    )
    tmp.replace(RAW / "receipt.json")
    print("complete", len(files), flush=True)


if __name__ == "__main__":
    main()
