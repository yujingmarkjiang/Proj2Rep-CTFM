#!/usr/bin/env python3
"""Rebuild only the94 selected native HU inputs, checking their prior identities."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import osic_native_cache as native
from encoder_nnfoundation import ROOT, save, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-manifest",
        type=Path,
        default=ROOT / "results/nnfoundation_encoder/native_manifest.json",
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "results/osic_features_20261114/manifest.json",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-patients", type=int)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "results/nnfoundation_encoder/native_rebuild_receipt.json",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("Use1..32 CPU workers")
    expected = json.loads(args.expected_manifest.read_text())
    if sha256(args.source_manifest) != expected["source_manifest_sha256"]:
        raise ValueError("Original image-QC manifest changed")
    indexed = {
        r["patient_id"]: r
        for r in json.loads(args.source_manifest.read_text())["records"]
    }
    selected = expected["records"][: args.max_patients]
    directories = {(ROOT / r["nifti_path"]).parent for r in selected}
    if len(directories) != 1 or not next(iter(directories)).is_relative_to(
        ROOT / "data/interim"
    ):
        raise ValueError(
            "Only project-local temporary native cache paths are permitted"
        )
    native.DESTINATION = next(iter(directories))
    native.DESTINATION.mkdir(parents=True, exist_ok=True)
    checked = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = {
            pool.submit(native.prepare, indexed[r["patient_id"]]): r for r in selected
        }
        for future in as_completed(jobs):
            wanted, rebuilt = jobs[future], future.result()
            if rebuilt["nifti_sha256"] != wanted["nifti_sha256"]:
                raise ValueError(
                    "Rebuilt native HU/geometry differs from the extraction input"
                )
            checked.append(
                {
                    "patient_id": rebuilt["patient_id"],
                    "nifti_sha256": rebuilt["nifti_sha256"],
                    "bytes": rebuilt["bytes"],
                }
            )
    save(
        args.receipt,
        {
            "status": "passed",
            "patients": len(checked),
            "expected_manifest_sha256": sha256(args.expected_manifest),
            "source_manifest_sha256": sha256(args.source_manifest),
            "rebuild_script_sha256": sha256(__file__),
            "source_DICOM_hashes_HU_and_affines_revalidated": True,
            "records": checked,
        },
    )
    print(json.dumps({"status": "passed", "patients": len(checked)}), flush=True)


if __name__ == "__main__":
    main()
