"""Expand TCIA full-dose sampling and include independent abdominal cases."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
from pathlib import Path

from acquire_projection_training import ROOT, RAW as PRIOR_RAW, get, key, fetch
from prepare_projection_training import BANK as PRIOR_BANK, convert
from ingest_ct_device import sha

RAW = ROOT / "data/raw/public/ctpd_expanded"
BANK = ROOT / "data/processed/ctpd_expanded"
RESULT = ROOT / "results/ctpd_expanded"
CHECKPOINT = ROOT / "checkpoints/ctpd_expanded"


def write_json(path, value):
    tmp = path.with_suffix(".part.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def catalog():
    p = RAW / "catalog.json"
    if not p.exists():
        write_json(
            p, get("getSeries", {"Collection": "LDCT-and-Projection-data"}).json()
        )
    rows = [
        r
        for r in json.loads(p.read_text())
        if r.get("BodyPartExamined") == "ABDOMEN"
        and r.get("SeriesDescription", "").lower() == "full dose projections"
    ]
    prior = json.loads((PRIOR_RAW / "partition.json").read_text())
    records = [
        dict(r, region="chest", views=384 if r["split"] == "train" else 64)
        for r in prior
    ]
    for vendor in sorted({r["Manufacturer"] for r in rows}):
        group = sorted(
            (r for r in rows if r["Manufacturer"] == vendor),
            key=lambda r: key(r["PatientID"]),
        )
        for i, r in enumerate(group):
            records.append(
                dict(
                    patient=r["PatientID"],
                    vendor=vendor,
                    series=r["SeriesInstanceUID"],
                    region="abdomen",
                    split="transfer" if i < 10 else "train",
                    views=64 if i < 10 else 128,
                )
            )
    if len(rows) != 100 or len({r["patient"] for r in records}) != len(records):
        raise ValueError("Unexpected or overlapping source cohort")
    return records


def select(r):
    folder = RAW / r["patient"]
    folder.mkdir(exist_ok=True)
    n = r["views"]
    file = folder / "uids.json"
    if file.exists():
        ids = json.loads(file.read_text())
    else:
        ids = get("getSOPInstanceUIDs", {"SeriesInstanceUID": r["series"]}).json()
        ids = sorted({i["SOPInstanceUID"] for i in ids}, key=key)[:n]
        write_json(file, ids)
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError("Unexpected series coverage")
    skip = 0
    if r["region"] == "chest":
        prev = json.loads((PRIOR_RAW / r["patient"] / "uids.json").read_text())
        if ids[: len(prev)] != prev:
            raise ValueError("Prior chest sample is not nested")
        skip = len(prev)
    return [(r, i, uid) for i, uid in enumerate(ids) if i >= skip]


def prepare(item):
    r, entries = item
    return convert((r, entries), raw=RAW, bank=BANK, expected_views=r["views"])


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    BANK.mkdir(parents=True, exist_ok=True)
    records = catalog()
    write_json(RAW / "partition.json", records)
    original = json.loads((PRIOR_RAW / "receipt.json").read_text())["files"]
    for f in original:
        target = RAW / f["path"]
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            os.link(PRIOR_RAW / f["path"], target)
    with ThreadPoolExecutor(24) as pool:
        tasks = [t for group in pool.map(select, records) for t in group]
        print("Downloading additional projections", len(tasks), flush=True)
        files = list(original)
        for i, f in enumerate(pool.map(partial(fetch, root=RAW), tasks), 1):
            files.append(f)
            if i % 512 == 0:
                print(i, "/", len(tasks), flush=True)
    if len(files) != len({f["sop"] for f in files}) or len(files) != sum(
        r["views"] for r in records
    ):
        raise ValueError("Repeated or missing projections")
    write_json(
        RAW / "receipt.json",
        {"doi": "10.7937/9npb-2637", "license": "CC BY 4.0", "files": files},
    )
    groups = {r["patient"]: [] for r in records}
    for f in files:
        groups[Path(f["path"]).parent.name].append(f)
    prior = {
        r["patient"]: r
        for r in json.loads((PRIOR_BANK / "manifest.json").read_text())["records"]
    }
    converted = {}
    todo = []
    for r in records:
        patient = r["patient"]
        if r["region"] == "chest" and r["split"] != "train":
            source = PRIOR_BANK / (patient + ".npz")
            target = BANK / source.name
            if not target.exists():
                os.link(source, target)
            if sha(target) != prior[patient]["sha256"]:
                raise ValueError("Prior evaluation sample changed")
            converted[patient] = dict(prior[patient], **r)
        else:
            todo.append((r, sorted(groups[patient], key=lambda f: f["path"])))
    with ProcessPoolExecutor(16) as pool:
        for row in pool.map(prepare, todo):
            converted[row["patient"]] = row
    write_json(
        BANK / "manifest.json",
        {
            "source_receipt": sha(RAW / "receipt.json"),
            "records": [converted[r["patient"]] for r in records],
        },
    )


if __name__ == "__main__":
    main()
