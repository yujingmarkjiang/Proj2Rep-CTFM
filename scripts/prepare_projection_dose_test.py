"""Build a simulated reduced-dose challenge for the same held-out chest patients."""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

from acquire_projection_training import ROOT, RAW as PRIOR_RAW, fetch, get, key
from expand_projection_data import write_json
from ingest_ct_device import sha
from prepare_projection_training import convert

RAW = ROOT / "data/raw/public/ctpd_chest_reduced"
BANK = ROOT / "data/processed/ctpd_chest_reduced"


def select(record):
    folder = RAW / record["patient"]
    folder.mkdir(exist_ok=True)
    cache = folder / "uids.json"
    if not cache.exists():
        rows = get("getSOPInstanceUIDs", {"SeriesInstanceUID": record["series"]}).json()
        write_json(cache, sorted({r["SOPInstanceUID"] for r in rows}, key=key)[:64])
    ids = json.loads(cache.read_text())
    if len(set(ids)) != 64 or len(ids) != 64:
        raise ValueError("Expected 64 distinct reduced-dose views")
    return [(record, i, sop) for i, sop in enumerate(ids)]


def build(item):
    return convert(item, raw=RAW, bank=BANK, expected_views=64)


def main():
    RAW.mkdir(exist_ok=True, parents=True)
    BANK.mkdir(exist_ok=True, parents=True)
    test = {
        r["patient"]: r
        for r in json.loads((PRIOR_RAW / "partition.json").read_text())
        if r["split"] == "test"
    }
    catalog = json.loads((PRIOR_RAW / "catalog.json").read_text())
    records = []
    for r in catalog:
        patient = r.get("PatientID")
        if (
            patient in test
            and r.get("SeriesDescription", "").lower() == "low dose projections"
        ):
            if (
                r["Manufacturer"] != test[patient]["vendor"]
                or r["SeriesInstanceUID"] == test[patient]["series"]
            ):
                raise ValueError("Inconsistent lower-dose series")
            records.append(
                dict(
                    patient=patient,
                    series=r["SeriesInstanceUID"],
                    vendor=r["Manufacturer"],
                    split="reduced_dose",
                    region="chest",
                )
            )
    if sorted(test) != sorted(r["patient"] for r in records):
        raise ValueError("Expected one reduced-dose series per chest test patient")
    write_json(RAW / "partition.json", records)
    with ThreadPoolExecutor(12) as pool:
        tasks = [t for group in pool.map(select, records) for t in group]
        files = list(pool.map(partial(fetch, root=RAW), tasks))
    write_json(
        RAW / "receipt.json",
        {"doi": "10.7937/9npb-2637", "license": "CC BY 4.0", "files": files},
    )
    groups = {r["patient"]: [] for r in records}
    for (r, _, _), entry in zip(tasks, files, strict=True):
        groups[r["patient"]].append(entry)
    with ProcessPoolExecutor(12) as pool:
        result = list(pool.map(build, [(r, groups[r["patient"]]) for r in records]))
    write_json(
        BANK / "manifest.json",
        {"source_receipt": sha(RAW / "receipt.json"), "records": result},
    )
    print(
        "Prepared",
        len(records),
        "patients",
        len(files),
        "reduced-dose views",
        flush=True,
    )


if __name__ == "__main__":
    main()
