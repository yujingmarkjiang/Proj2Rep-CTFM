'Download complete chest (or, with --body ABDOMEN, abdomen) series from TCIA LDCT-and-Projection-data.'

import argparse
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/ctpd_full"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
ORDER = ["full dose images", "full dose projections", "low dose images", "low dose projections"]


def catalog(body="CHEST"):
    path = RAW / "catalog.json"
    if not path.exists():
        res = requests.get(API + "getSeries", params={"Collection": "LDCT-and-Projection-data"}, timeout=120)
        res.raise_for_status()
        path.write_text(json.dumps(res.json()))
    rows = [
        r for r in json.loads(path.read_text())
        if r.get("BodyPartExamined") == body and r["PatientID"][0] in "CL" and (r.get("SeriesDescription") or "").lower() in ORDER
    ]  # fmt: skip
    return sorted(rows, key=lambda r: (ORDER.index(r["SeriesDescription"].lower()), r["PatientID"]))


def verify(path, expected_count):
    """Check each DICOM member against the provider MD5 manifest."""
    with ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".dcm")]
        manifest = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != expected_count or len(manifest) != 1:
            raise ValueError(f"{path.name}: {len(names)} members, expected {expected_count}")
        rows = list(csv.reader(io.StringIO(z.read(manifest[0]).decode())))
        md5 = {r[0]: r[1] for r in rows[1:]}
        for n in names:
            if hashlib.md5(z.read(n)).hexdigest() != md5[n]:  # noqa: S324
                raise ValueError(f"{path.name}: checksum mismatch in {n}")
    return len(names)


def fetch(r):
    kind = r["SeriesDescription"].lower().replace(" ", "_")
    folder = RAW / r["PatientID"]
    folder.mkdir(parents=True, exist_ok=True)
    path, receipt = folder / f"{kind}.zip", folder / f"{kind}.json"
    if receipt.exists() and path.exists():
        return json.loads(receipt.read_text())
    for attempt in range(6):
        try:
            tmp = path.with_suffix(".part")
            with requests.get(API + "getImageWithMD5Hash", params={"SeriesInstanceUID": r["SeriesInstanceUID"]},
                              stream=True, timeout=(30, 600)) as res:  # fmt: skip
                res.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in res.iter_content(1 << 22):
                        f.write(chunk)
            n = verify(tmp, int(r["ImageCount"]))
            tmp.replace(path)
            out = {"patient": r["PatientID"], "kind": kind, "series": r["SeriesInstanceUID"],
                   "manufacturer": r["Manufacturer"], "members": n, "bytes": path.stat().st_size}  # fmt: skip
            receipt.write_text(json.dumps(out, indent=2) + "\n")
            print(time.strftime("%H:%M:%S"), "done", r["PatientID"], kind, n, round(out["bytes"] / 1e9, 2), "GB", flush=True)
            return out
        except Exception as error:  # noqa: BLE001
            print(time.strftime("%H:%M:%S"), "retry", r["PatientID"], kind, attempt, repr(error)[:200], flush=True)
            time.sleep(30 * (attempt + 1))
    print("FAILED", r["PatientID"], kind, flush=True)
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--body", default="CHEST", choices=["CHEST", "ABDOMEN"])
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    rows = catalog(a.body)[: a.limit]
    print(len(rows), "series", round(sum(int(r["FileSize"]) for r in rows) / 1e9, 1), "GB", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        done = [x for x in pool.map(fetch, rows) if x]
    (RAW / ("manifest.json" if a.body == "CHEST" else f"manifest_{a.body.lower()}.json")).write_text(json.dumps(done, indent=2) + "\n")
    print("complete", len(done), "of", len(rows), flush=True)
