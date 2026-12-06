#!/usr/bin/env python3
"""Audited OSIC training-only physical-volume inputs and frozen CT-FM features."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/osic_fibrosis"
PROCESSED = ROOT / "data/processed/osic_fvc"
VERSION = "physical_LPS_to_SPL64_HU_v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def save_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with partial.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    if path.exists() and digest(path) != digest(partial):
        raise ValueError("Refusing to replace changed derived artifact")
    partial.replace(path)


def training_patients(raw):
    
    with (raw / "train.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    patients = sorted({row["Patient"] for row in rows})
    if not patients or any(not p.replace("_", "").isalnum() for p in patients):
        raise ValueError("Invalid training patient identifiers")
    return patients


def geometry(headers):
    """Return sorted slice indices and the source [slice,row,column] LPS affine."""
    if len(headers) < 2:
        raise ValueError("Fewer than two CT slices")
    if len({str(h.SeriesInstanceUID) for h in headers}) != 1:
        raise ValueError("Multiple SeriesInstanceUIDs in patient folder")
    if len({str(h.StudyInstanceUID) for h in headers}) != 1:
        raise ValueError("Multiple StudyInstanceUIDs in patient folder")
    frames = {str(h.get("FrameOfReferenceUID", "")) for h in headers}
    if len(frames) != 1 or not next(iter(frames)):
        raise ValueError("Missing or varying frame of reference")
    reference = headers[0]
    orientation = np.asarray(reference.ImageOrientationPatient, dtype=float)
    spacing = np.asarray(reference.PixelSpacing, dtype=float)
    if orientation.shape != (6,) or spacing.shape != (2,):
        raise ValueError("Invalid orientation/pixel-spacing dimensions")
    if not np.isfinite([*orientation, *spacing]).all() or (spacing <= 0).any():
        raise ValueError("Invalid orientation/pixel-spacing values")
    
    col_direction, row_direction = orientation[:3], orientation[3:]
    if not np.allclose(
        [np.linalg.norm(col_direction), np.linalg.norm(row_direction)], 1, atol=1e-4
    ):
        raise ValueError("Nonunit DICOM orientation vectors")
    if abs(float(np.dot(col_direction, row_direction))) > 1e-4:
        raise ValueError("Nonorthogonal DICOM orientation vectors")
    normal = np.cross(col_direction, row_direction)
    positions = []
    for header in headers:
        if str(header.get("Modality", "")) != "CT":
            raise ValueError("Non-CT image")
        if int(header.get("NumberOfFrames", 1)) != 1:
            raise ValueError("Unsupported multiframe CT")
        if "LOCALIZER" in str(header.get("ImageType", "")).upper():
            raise ValueError("Localizer/scout in patient image folder")
        if (int(header.Rows), int(header.Columns)) != (
            int(reference.Rows),
            int(reference.Columns),
        ):
            raise ValueError("Varying image matrix")
        if not np.allclose(
            header.ImageOrientationPatient, orientation, atol=1e-4, rtol=0
        ):
            raise ValueError("Varying slice orientation")
        if not np.allclose(header.PixelSpacing, spacing, atol=1e-4, rtol=1e-4):
            raise ValueError("Varying pixel spacing")
        position = np.asarray(header.ImagePositionPatient, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Invalid slice position")
        positions.append(position)
    positions = np.stack(positions)
    projections = positions @ normal
    order = np.argsort(projections)
    ordered = positions[order]
    differences = np.diff(projections[order])
    dz = float(np.median(differences))
    if dz <= 0 or (differences <= 0).any():
        raise ValueError("Duplicate/nonincreasing physical slice positions")
    if not np.allclose(differences, dz, atol=0.02, rtol=0.02):
        raise ValueError("Irregular physical slice spacing")
    slice_step = np.median(np.diff(ordered, axis=0), axis=0)
    predicted = ordered[0] + np.arange(len(ordered))[:, None] * slice_step
    if not np.allclose(ordered, predicted, atol=0.02, rtol=0):
        raise ValueError("Nonaffine in-plane slice-position drift")
    axes = np.column_stack(
        [slice_step, row_direction * spacing[0], col_direction * spacing[1]]
    )
    if not np.isfinite(axes).all() or abs(np.linalg.det(axes)) < 1e-8:
        raise ValueError("Singular physical voxel affine")
    affine = np.eye(4)
    affine[:3, :3], affine[:3, 3] = axes, ordered[0]
    return (
        order,
        affine,
        {
            "source_orientation_patient": orientation.tolist(),
            "source_pixel_spacing_mm": spacing.tolist(),
            "source_normal_slice_spacing_mm": dz,
            "source_slice_step_lps_mm": slice_step.tolist(),
            "source_shape": [len(headers), int(reference.Rows), int(reference.Columns)],
            "source_array_axes": ["slice", "row", "column"],
            "source_affine_lps": affine.tolist(),
            "series_uid": str(reference.SeriesInstanceUID),
            "study_uid": str(reference.StudyInstanceUID),
            "frame_of_reference_uid": next(iter(frames)),
            "geometry_tolerance": "orientation_atol1e-4; slice-spacing_atol0.02mm_rtol0.02; affine-position_atol0.02mm",
        },
    )


def resample_spl(volume, affine, size=64):
    """Cover physical LPS voxel-center bounding box in superior/posterior/left order."""
    from scipy.ndimage import map_coordinates

    if volume.ndim != 3 or min(volume.shape) < 2 or not np.isfinite(volume).all():
        raise ValueError("Invalid finite 3D source volume")
    corners = np.asarray(
        list(itertools.product(*[(0, n - 1) for n in volume.shape])), float
    )
    physical = corners @ affine[:3, :3].T + affine[:3, 3]
    lo, hi = physical.min(axis=0), physical.max(axis=0)
    if not np.isfinite([*lo, *hi]).all() or ((hi - lo) <= 0).any():
        raise ValueError("Degenerate physical volume extent")
    zz, yy, xx = np.meshgrid(
        np.linspace(lo[2], hi[2], size),
        np.linspace(lo[1], hi[1], size),
        np.linspace(lo[0], hi[0], size),
        indexing="ij",
    )
    lps = np.stack([xx, yy, zz])
    indices = np.linalg.solve(
        affine[:3, :3], (lps - affine[:3, 3, None, None, None]).reshape(3, -1)
    )
    
    
    for axis, n in enumerate(volume.shape):
        indices[axis, np.isclose(indices[axis], 0, atol=1e-7, rtol=0)] = 0
        indices[axis, np.isclose(indices[axis], n - 1, atol=1e-7, rtol=0)] = n - 1
    hu = map_coordinates(
        volume,
        indices.reshape(3, size, size, size),
        order=1,
        mode="constant",
        cval=-1024,
        prefilter=False,
    )
    normalized = np.clip((hu + 1024) / 3072, 0, 1).astype(np.float16)
    return normalized, {
        "target_orientation": "SPL",
        "target_shape": [size] * 3,
        "physical_bbox_lps_mm": [lo.tolist(), hi.tolist()],
        "target_spacing_spl_mm": ((hi - lo)[::-1] / (size - 1)).tolist(),
        "intensity": "Per-slice HU rescale, clip[-1024,2048], scale[0,1]",
        "interpolation": "physical-affine linear; outside source FOV=-1024HU",
        "segmentation_applied": False,
    }


def prepare_patient(task):
    import pydicom

    patient, entries, raw, output, script_sha = task
    start = time.monotonic()
    try:
        if not entries:
            raise ValueError("No source DICOMs in original file manifest")
        datasets, source_records = [], []
        for entry in entries:
            relative = Path(entry["path"])
            if relative.parts[:2] != ("train", patient):
                raise ValueError("Source path is not this training patient")
            path = Path(raw) / relative
            if path.is_symlink() or not path.resolve().is_relative_to(
                Path(raw).resolve()
            ):
                raise ValueError("Source path escapes immutable raw tree")
            payload = path.read_bytes()
            if (
                len(payload) != entry["bytes"]
                or hashlib.sha256(payload).hexdigest() != entry["sha256"]
            ):
                raise ValueError("Source DICOM no longer matches acquisition manifest")
            dataset = pydicom.dcmread(io.BytesIO(payload))
            if str(dataset.get("PatientID", "")) != patient:
                raise ValueError("DICOM PatientID differs from clinical/file patient")
            datasets.append(dataset)
            source_records.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": entry["sha256"],
                    "bytes": entry["bytes"],
                }
            )
        order, affine, info = geometry(datasets)
        arrays = []
        for index in order:
            dataset = datasets[int(index)]
            pixels = dataset.pixel_array.astype(np.float32)
            slope, intercept = (
                float(dataset.get("RescaleSlope", 1)),
                float(dataset.get("RescaleIntercept", 0)),
            )
            if not np.isfinite([slope, intercept]).all() or slope == 0:
                raise ValueError("Invalid per-slice HU rescale")
            array = pixels * slope + intercept
            if (
                array.shape != tuple(info["source_shape"][1:])
                or not np.isfinite(array).all()
            ):
                raise ValueError("Invalid decoded CT slice")
            arrays.append(array)
        volume = np.stack(arrays)
        cube, target = resample_spl(volume, affine)
        signature = hashlib.sha256(
            json.dumps(
                {
                    "sources": source_records,
                    "preprocessing": VERSION,
                    "script_sha256": script_sha,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        cache = Path(output) / "cubes" / f"{patient}_{signature[:12]}.npy"
        save_array(cache, cube)
        return {
            "patient_id": patient,
            "status": "prepared",
            "cache_path": str(cache.relative_to(ROOT)),
            "cache_sha256": digest(cache),
            "source_files": source_records,
            "source_manifest_record_count": len(entries),
            "geometry": {**info, **target},
            "preprocessing_seconds": time.monotonic() - start,
        }
    except Exception as exc:  # noqa: BLE001 -- each patient gets an explicit auditable exclusion
        return {
            "patient_id": patient,
            "status": "excluded",
            "reason": f"{type(exc).__name__}: {exc}",
            "source_manifest_record_count": len(entries),
            "raw_files_retained": True,
            "preprocessing_seconds": time.monotonic() - start,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=ROOT / "results/osic_features_20261114"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.batch_size < 1:
        parser.error("workers must be1..8 and batch-size positive")
    if args.device not in {"cuda:0", "cuda:1", "cuda:2", "cuda:3"}:
        parser.error("Use one of GPU0..3 reserved for this project")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    source_path = ROOT / "data/manifests/osic_files.jsonl"
    source_quality_path = ROOT / "results/osic_download/source_quality.json"
    source_quality = json.loads(source_quality_path.read_text())
    flagged = {
        Path(issue["path"]).parts[1]: issue["path"]
        for issue in source_quality["issues"]
        if Path(issue["path"]).parts[0] == "train"
    }
    patients = training_patients(RAW)
    entries = [json.loads(line) for line in source_path.read_text().splitlines()]
    by_patient = {p: [] for p in patients}
    for entry in entries:
        parts = Path(entry["path"]).parts
        if (
            len(parts) == 3
            and parts[0] == "train"
            and parts[1] in by_patient
            and parts[2].endswith(".dcm")
        ):
            by_patient[parts[1]].append(entry)
    exclusions = [
        {
            "patient_id": p,
            "status": "excluded",
            "reason": "Confirmed publisher-corrupt JPEG slice; whole patient excluded before decoding",
            "source_issue_path": flagged[p],
            "raw_files_retained": True,
        }
        for p in patients
        if p in flagged
    ]
    script_sha = digest(Path(__file__))
    config = {
        "created_utc": datetime.now(UTC).isoformat(),
        "preprocessing_version": VERSION,
        "training_patients": len(patients),
        "source_manifest_sha256": digest(source_path),
        "source_quality_sha256": digest(source_quality_path),
        "script_sha256": script_sha,
        "clinical_csv_sha256": digest(RAW / "train.csv"),
        "test_csv_or_images_read": False,
        "encoder": "original pretrained CT-FM, frozen parameters and buffers",
        "device": args.device,
        "preprocessing": "Full physical voxel-center bounding box to64cube SPL; no segmentation",
        "limitations": [
            "Coarse whole-thorax engineering resolution can remove subtle pathology.",
            "Frozen features and this small convenience cohort do not establish clinical validity.",
            "Public foundation pretraining overlap remains possible.",
        ],
    }
    save(run / "config.json", config)
    tasks = [
        (p, by_patient[p], str(RAW), str(PROCESSED), script_sha)
        for p in patients
        if p not in flagged
    ]
    prepared = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(prepare_patient, task): task[0] for task in tasks}
        for future in as_completed(pending):
            result = future.result()
            if result["status"] == "prepared":
                prepared.append(result)
            else:
                exclusions.append(result)
            progress = {
                "prepared": len(prepared),
                "excluded": len(exclusions),
                "total": len(patients),
                "last_patient": result["patient_id"],
                "last_status": result["status"],
                "elapsed_seconds": time.monotonic() - started,
            }
            save(run / "heartbeat.json", progress)
            print(json.dumps({"event": "patient_prepared", **progress}), flush=True)
    prepared.sort(key=lambda r: r["patient_id"])
    exclusions.sort(key=lambda r: r["patient_id"])
    save(run / "prepared.json", {"records": prepared, "exclusions": exclusions})
    if not prepared:
        raise ValueError("No geometry-valid training volumes")
    import torch
    from ct_pilot import load_model

    torch.set_num_threads(2)
    checkpoint = ROOT / "models/pretrained/ct_fm/model.safetensors"
    checkpoint_before = digest(checkpoint)
    model = load_model(args.device).requires_grad_(False).eval()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    feature_start = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(prepared), args.batch_size):
            batch = prepared[start : start + args.batch_size]
            arrays = []
            for record in batch:
                path = ROOT / record["cache_path"]
                if digest(path) != record["cache_sha256"]:
                    raise ValueError(
                        "Preprocessed cache changed before feature extraction"
                    )
                arrays.append(np.load(path, allow_pickle=False).astype(np.float32))
            x = torch.from_numpy(np.stack(arrays)[:, None]).to(args.device)
            features = model(x)[-1].float().mean(dim=(2, 3, 4)).cpu().numpy()
            if features.shape != (len(batch), 512) or not np.isfinite(features).all():
                raise ValueError("Invalid frozen encoder features")
            for record, feature in zip(batch, features, strict=True):
                path = (
                    PROCESSED
                    / "features"
                    / f"{record['patient_id']}_{record['cache_sha256'][:12]}.npy"
                )
                save_array(path, feature.astype(np.float32))
                record.update(
                    features_path=str(path.relative_to(ROOT)),
                    features_sha256=digest(path),
                    feature_shape=[512],
                    status="features_ready",
                )
            print(
                json.dumps(
                    {
                        "event": "feature_batch",
                        "patients": min(start + len(batch), len(prepared)),
                        "total": len(prepared),
                    }
                ),
                flush=True,
            )
    unchanged = all(
        torch.equal(before[key], value) for key, value in model.state_dict().items()
    )
    if not unchanged or digest(checkpoint) != checkpoint_before:
        raise ValueError("Frozen foundation model/checkpoint changed")
    manifest = {
        "status": "passed",
        "config": config,
        "records": prepared,
        "exclusions": exclusions,
        "encoder_checkpoint_sha256": checkpoint_before,
        "encoder_config_sha256": digest(
            ROOT / "metadata/models_sources/ct_fm/config.json"
        ),
        "base_checkpoint_sha256": checkpoint_before,
        "encoder_trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "encoder_parameters_require_grad": any(
            p.requires_grad for p in model.parameters()
        ),
        "encoder_parameters_and_buffers_unchanged": unchanged,
        "optimizer_used": False,
        "patients_with_features": len(prepared),
        "excluded_patients": len(exclusions),
        "elapsed_seconds": time.monotonic() - started,
        "feature_extraction_seconds": time.monotonic() - feature_start,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "completed_utc": datetime.now(UTC).isoformat(),
    }
    save(run / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "event": "completed",
                "patients_with_features": len(prepared),
                "excluded_patients": len(exclusions),
                "manifest": str(run / "manifest.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
