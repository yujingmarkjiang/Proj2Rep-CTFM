"""Verify identities, calibration layout and original sample parity in the expanded study."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from acquire_projection_training import RAW as PRIOR_RAW
from expand_projection_data import BANK, RAW, RESULT, write_json
from prepare_projection_dose_test import BANK as DOSE_BANK, RAW as DOSE_RAW
from prepare_projection_training import BANK as PRIOR_BANK
from ingest_ct_device import sha


def read(path):
    return json.loads(path.read_text())


def main():
    old = {r["patient"]: r for r in read(PRIOR_BANK / "manifest.json")["records"]}
    old_sops = {
        f["sop"]: f["sha256"] for f in read(PRIOR_RAW / "receipt.json")["files"]
    }
    ids = {}
    used = set()
    summary = {}
    for root, bank in ((RAW, BANK), (DOSE_RAW, DOSE_BANK)):
        manifest = read(bank / "manifest.json")
        receipt = root / "receipt.json"
        if sha(receipt) != manifest["source_receipt"]:
            raise ValueError("Unrecognized acquisition receipt")
        groups = {}
        for f in read(receipt)["files"]:
            patient = Path(f["path"]).parent.name
            groups.setdefault(patient, []).append(f)
            if (
                f["sop"] in used
                or f["sop"] in old_sops
                and f["sha256"] != old_sops[f["sop"]]
            ):
                raise ValueError("SOP identity or digest mismatch")
            used.add(f["sop"])
        for r in manifest["records"]:
            patient = r["patient"]
            role = r["split"]
            ids.setdefault(role, set()).add(patient)
            cohort = r["region"] + "_" + role
            group = summary.setdefault(
                cohort,
                dict(
                    patients=0,
                    views=0,
                    native_readings=0,
                    vendors=Counter(),
                    layouts=Counter(),
                ),
            )
            n, h, w = r["shape"]
            if len(groups[patient]) != n or any(
                f["log_transform"] != "YES" for f in r["source_corrections"]
            ):
                raise ValueError("Invalid input count or calibration domain")
            group["patients"] += 1
            group["views"] += n
            group["native_readings"] += math.prod(r["shape"])
            group["vendors"][r["vendor"]] += 1
            group["layouts"][f"{h}x{w}"] += 1
            path = bank / (patient + ".npz")
            if sha(path) != r["sha256"]:
                raise ValueError("Bank data mismatch")
            if root == RAW and r["region"] == "chest":
                if old[patient]["split"] != role:
                    raise ValueError("Chest partition changed")
                with np.load(path) as new, np.load(PRIOR_BANK / path.name) as prev:
                    if any(
                        not np.array_equal(new[k][: len(prev[k])], prev[k])
                        for k in prev.files
                    ):
                        raise ValueError(
                            "Existing native samples, geometry or calibration changed"
                        )
    if used & old_sops.keys() != old_sops.keys():
        raise ValueError("Original views missing")
    if ids["test"] != ids["reduced_dose"] or any(
        ids[a] & ids[b]
        for a, b in (
            ("train", "validation"),
            ("train", "test"),
            ("train", "transfer"),
            ("validation", "test"),
            ("validation", "transfer"),
            ("test", "transfer"),
        )
    ):
        raise ValueError("Patient split mismatch")
    write_json(
        RESULT / "data_audit.json",
        dict(
            cohorts=summary,
            distinct_people=len(set.union(*ids.values())),
            distinct_views=len(used),
            additional_views=len(used) - len(old_sops),
            all_prior_views_and_metadata_match=True,
            source_receipts={
                root.name: sha(root / "receipt.json") for root in (RAW, DOSE_RAW)
            },
        ),
    )


if __name__ == "__main__":
    main()
