#!/usr/bin/env python3
"""Temporary native-resolution HU NIfTI cache for frozen-encoder comparison."""

from __future__ import annotations

import hashlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from osic_features import ROOT, geometry, save

SOURCE = ROOT / "results/osic_features_20261114/manifest.json"
DESTINATION = ROOT / "data/interim/osic_native_v2"
RESULT = ROOT / "results/osic_native_20261114"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(record):
    patient = record["patient_id"]
    target = DESTINATION / f"{patient}.nii"
    receipt = DESTINATION / f"{patient}.json"
    source_signature = hashlib.sha256(
        json.dumps(record["source_files"], sort_keys=True).encode()
    ).hexdigest()
    if receipt.exists() and target.exists():
        existing = json.loads(receipt.read_text())
        if (
            existing["source_signature"] == source_signature
            and digest(target) == existing["nifti_sha256"]
        ):
            return existing
        raise ValueError("Refusing changed native cache")
    datasets = []
    for source in record["source_files"]:
        path = ROOT / source["path"]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != source["sha256"]:
            raise ValueError(f"Source hash changed for {patient}")
        datasets.append(pydicom.dcmread(io.BytesIO(payload)))
    order, affine_lps, details = geometry(datasets)
    planes = []
    for i in order:
        ds = datasets[int(i)]
        planes.append(
            ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1))
            + float(ds.get("RescaleIntercept", 0))
        )
    hu = np.stack(planes)
    if not np.isfinite(hu).all():
        raise ValueError("Nonfinite HU")
    
    if (
        hu.min() >= -32768
        and hu.max() <= 32767
        and np.allclose(hu, np.rint(hu), atol=1e-5, rtol=0)
    ):
        hu = np.rint(hu).astype(np.int16)
    affine_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps
    image = nib.Nifti1Image(hu, affine_ras)
    image.header.set_xyzt_units("mm")
    image.header.set_slope_inter(1, 0)
    image.set_sform(affine_ras, code=2)
    image.set_qform(None, code=0)  
    partial = target.with_name(target.stem + ".partial.nii")
    nib.save(image, partial)
    loaded = nib.load(partial)
    if not np.allclose(loaded.affine, affine_ras, atol=1e-4, rtol=1e-5):
        raise ValueError("Native physical affine changed in NIfTI serialization")
    if not np.array_equal(np.asanyarray(loaded.dataobj), hu):
        raise ValueError("Native HU changed during serialization")
    partial.replace(target)
    result = {
        "patient_id": patient,
        "nifti_path": str(target.relative_to(ROOT)),
        "nifti_sha256": digest(target),
        "bytes": target.stat().st_size,
        "source_signature": source_signature,
        "source_shape": list(hu.shape),
        "affine_ras": affine_ras.tolist(),
        "axis_codes": list(nib.aff2axcodes(affine_ras)),
        "hu_min": float(hu.min()),
        "hu_max": float(hu.max()),
        "dtype": str(hu.dtype),
        "intensity": "Per-DICOM-slice slope/intercept applied once; NIfTI already HU",
        "geometry": details,
        "temporary_cache": True,
    }
    save(receipt, result)
    return result


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE.read_text())
    records, errors = [], []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending = {
            pool.submit(prepare, row): row["patient_id"] for row in source["records"]
        }
        for future in as_completed(pending):
            patient = pending[future]
            try:
                records.append(future.result())
            except Exception as error:  # noqa: BLE001 -- record failed cases; never substitute inputs
                errors.append(
                    {"patient_id": patient, "error": f"{type(error).__name__}: {error}"}
                )
            if (len(records) + len(errors)) % 10 == 0:
                print(
                    json.dumps(
                        {
                            "event": "native_cache_progress",
                            "complete": len(records),
                            "errors": len(errors),
                            "total": len(pending),
                        }
                    ),
                    flush=True,
                )
    report = {
        "status": "passed" if not errors else "failed",
        "records": sorted(records, key=lambda r: r["patient_id"]),
        "errors": errors,
        "source_manifest_sha256": digest(SOURCE),
        "script_sha256": digest(__file__),
        "patients": len(records),
        "bytes": sum(r["bytes"] for r in records),
        "downsampling_applied": False,
        "cropping_applied": False,
        "intensity_calibrated": True,
        "temporary_cache": True,
        "elapsed_seconds": time.monotonic() - start,
        "purpose": "Native-input frozen-encoder comparison; no outcome labels read",
    }
    save(RESULT / "manifest.json", report)
    print(
        json.dumps({k: v for k, v in report.items() if k not in ["records", "errors"]}),
        flush=True,
    )
    if errors:
        raise RuntimeError(
            "Native input cache failed for one or more accepted subjects"
        )


if __name__ == "__main__":
    main()
