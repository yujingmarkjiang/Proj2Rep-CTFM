"""Import as-exported scanner samples and optionally embed a reconstructed chest series."""

import argparse
import hashlib
import io
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from osic_features import geometry
from pydicom.errors import InvalidDicomError
from pydicom.uid import CTImageStorage, RawDataStorage

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / "models/deployment/lung_compact_v1/nv_vision"
MAYO = "CtProjectionData-MayoClinc-v1"
FLAGS = [
    "beam_hardening",
    "gain",
    "dark_field",
    "flat_field",
    "bad_pixel",
    "scatter",
    "log_transform",
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sop_class(d):
    return str(d.get("SOPClassUID") or d.file_meta.MediaStorageSOPClassUID)


def series_files(folder, uid):
    series = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.upper() == "DICOMDIR":
            continue
        try:
            d = pydicom.dcmread(path, stop_before_pixels=True)
        except InvalidDicomError:
            if path.suffix.lower() in {".dcm", ".dicom"}:
                raise
            continue
        if d.get("Modality") == "CT" and "SeriesInstanceUID" in d:
            series.setdefault(str(d.SeriesInstanceUID), []).append((path, d))
    if uid is None and len(series) != 1:
        raise ValueError(
            f"Select one CT series using --series-uid. Found {list(series)}"
        )
    key = uid if uid is not None else next(iter(series))
    if key not in series:
        raise ValueError("Requested CT series missing")
    return series[key]


def projection_creator(d, group):
    creators = d.private_creators(group)
    if MAYO in creators:
        return MAYO
    if (
        str(d.get("Manufacturer", "")).upper() == "GE"
        and "CT IMG ACQUISITION" in creators
    ):
        return "CT IMG ACQUISITION"
    return None


def private(d, group, offset, fmt=None):
    creator = projection_creator(d, group)
    if creator is None:
        return None
    block = d.private_block(group, creator)
    if offset not in block:
        return None
    v = block[offset].value
    if isinstance(v, bytes):
        if fmt:
            v = struct.unpack(
                ("<" if d.file_meta.TransferSyntaxUID.is_little_endian else ">") + fmt,
                v,
            )[0]
        else:
            v = v.decode("ascii").strip(" \0")
    if fmt and not np.isfinite(v):
        raise ValueError("Nonfinite projection metadata")
    return v


def projection_info(d):
    if projection_creator(d, 0x7029) is None:
        raise ValueError("Unsupported raw object; expected Mayo DICOM-CT-PD")
    rows = private(d, 0x7029, 0x10, "H")
    cols = private(d, 0x7029, 0x11, "H")
    if not rows or not cols or rows * cols != int(d.Rows) * int(d.Columns):
        raise ValueError("Detector dimensions disagree with stored sample count")
    flags = {}
    for i, name in enumerate(FLAGS, 3):
        value = private(d, 0x7039, i)
        flags[name] = value if value in ("YES", "NO") else "UNKNOWN"
    return {
        "detector_rows": rows,
        "detector_columns": cols,
        "gantry_angle_rad": private(d, 0x7031, 1, "f"),
        "table_axis_position_mm": private(d, 0x7031, 2, "f"),
        "timestamp_ms": private(d, 0x7033, 0x67, "f"),
        "source_corrections": flags,
    }


def optional_values(d, key):
    return [float(v) for v in d[key].value] if key in d else None


def volume_embedding(samples, rows, affine, stage, device):
    hu = np.empty(samples.shape, np.float32)
    for i, r in enumerate(rows):
        if (
            r["rescale_slope"] is None
            or r["rescale_intercept"] is None
            or r["rescale_slope"] == 0
            or r["rescale_type"] not in ("HU", None)
            or not r["conventional_hu"]
        ):
            raise ValueError(
                "Embedding requires a conventional CT series with HU calibration"
            )
        hu[i] = (
            samples[i].astype(np.float32) * r["rescale_slope"] + r["rescale_intercept"]
        )
    if not np.isfinite(hu).all():
        raise ValueError("Nonfinite calibrated image")
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
    nii = nib.Nifti1Image(hu, ras)
    nii.header.set_xyzt_units("mm")
    nii.set_sform(ras, code=2)
    nii.set_qform(None, code=0)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "native.nii"
        nib.save(nii, path)
        subprocess.run(
            [
                str(ROOT / ".venv_nv_reason/bin/python"),
                str(VISION / "encode_ct.py"),
                "--model-dir",
                str(VISION),
                "--input",
                str(path),
                "--output",
                str(stage / "ct_embedding.npy"),
                "--device",
                device,
            ],
            check=True,
        )
    z = np.load(stage / "ct_embedding.npy", allow_pickle=False)
    if z.shape != (9, 2560) or not np.isfinite(z).all():
        raise ValueError("Invalid projected CT embedding")
    return {
        "file": "ct_embedding.npy",
        "shape": list(z.shape),
        "sha256": sha(stage / "ct_embedding.npy"),
        "weights_sha256": sha(VISION / "model.safetensors"),
        "encoder": "NV-Reason-CT compact vision",
        "input": "Separate HU-calibrated copy with publisher chest preprocessing",
    }


def ingest(
    folder,
    output,
    uid=None,
    embed=False,
    device="cuda:0",
    embed_projection=False,
    projection_checkpoint=None,
):
    if projection_checkpoint is not None and not embed_projection:
        raise ValueError("Selecting projection weights requires --embed-projections")
    folder = folder.resolve(strict=True)
    output = output.resolve()
    if not folder.is_dir() or output.is_relative_to(folder) or output.exists():
        raise ValueError("Choose a new output directory outside the input series")
    files = series_files(folder, uid)
    headers = [d for _, d in files]
    for key in ("PatientID", "StudyInstanceUID"):
        if len({str(d.get(key, "")) for d in headers}) != 1:
            raise ValueError(f"Mixed {key}")
    if len({str(d.SOPInstanceUID) for d in headers}) != len(files):
        raise ValueError("Repeated SOP instance")
    classes = {sop_class(d) for d in headers}
    if classes not in ({CTImageStorage}, {RawDataStorage}):
        raise ValueError(
            "Supported inputs are classic single-frame CT and Mayo DICOM-CT-PD"
        )
    projection = classes == {RawDataStorage}
    if embed_projection and not projection:
        raise ValueError("Projection encoder requires scanner projections")
    if projection and embed:
        raise ValueError("The pretrained image encoder requires reconstructed chest CT")
    aff = None
    geometry_issue = None
    if not projection:
        try:
            order, aff, _ = geometry(headers)
        except (ValueError, AttributeError, KeyError) as err:
            geometry_issue = str(err)
            if embed:
                raise ValueError(
                    f"Cannot embed nonuniform image geometry: {err}"
                ) from err
    if aff is None:
        
        order = sorted(
            range(len(files)), key=lambda i: int(headers[i].get("InstanceNumber") or 0)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        rows = []
        samples = None
        for i, j in enumerate(order):
            path, header = files[j]
            payload = path.read_bytes()
            d = pydicom.dcmread(io.BytesIO(payload))
            
            for key in (
                "SOPClassUID",
                "SOPInstanceUID",
                "PatientID",
                "StudyInstanceUID",
                "SeriesInstanceUID",
                "ImagePositionPatient",
                "PixelSpacing",
                "ImageOrientationPatient",
                "Rows",
                "Columns",
                "InstanceNumber",
                "FrameOfReferenceUID",
                "Modality",
                "ImageType",
            ):
                if d.get(key) != header.get(key):
                    raise ValueError("Source changed during import")
            if (
                int(d.get("NumberOfFrames", 1)) != 1
                or d.get("SamplesPerPixel") != 1
                or d.get("PhotometricInterpretation")
                not in ("MONOCHROME1", "MONOCHROME2")
            ):
                raise ValueError(
                    "Expected a single monochrome sample plane per instance"
                )
            a = d.pixel_array
            if a.ndim != 2 or a.dtype.kind not in "iu":
                raise ValueError("Expected stored integer samples")
            if samples is None:
                samples = np.lib.format.open_memmap(
                    stage / "stored_samples.npy", "w+", a.dtype, (len(files), *a.shape)
                )
            if samples.shape[1:] != a.shape or samples.dtype != a.dtype:
                raise ValueError("Variable sample layout within selected series")
            samples[i] = a
            desc = {
                "index": i,
                "instance": int(d.InstanceNumber)
                if d.get("InstanceNumber") is not None
                else None,
                "dicom_sha256": hashlib.sha256(payload).hexdigest(),
                "sample_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                "rescale_slope": float(d.RescaleSlope) if "RescaleSlope" in d else None,
                "rescale_intercept": float(d.RescaleIntercept)
                if "RescaleIntercept" in d
                else None,
            }
            if projection:
                desc.update(projection_info(d))
            else:
                image_type = [str(x).upper() for x in d.get("ImageType", [])]
                desc.update(
                    position_lps_mm=optional_values(d, "ImagePositionPatient"),
                    orientation=optional_values(d, "ImageOrientationPatient"),
                    pixel_spacing_mm=optional_values(d, "PixelSpacing"),
                    rescale_type=d.get("RescaleType"),
                    conventional_hu=(
                        d.get("RescaleType") == "HU"
                        or (
                            image_type[:1] == ["ORIGINAL"]
                            and "LOCALIZER" not in image_type
                            and str(d.get("MultiEnergyCTAcquisition", "NO")) == "NO"
                        )
                    ),
                )
            rows.append(desc)
        samples.flush()
        info = {
            "input_domain": "scanner_projections" if projection else "reconstructed_ct",
            "stored_array": "stored_samples.npy",
            "stored_layout": "instance, DICOM Rows, DICOM Columns",
            "shape": list(samples.shape),
            "dtype": samples.dtype.name,
            "array_sha256": sha(stage / "stored_samples.npy"),
            "processing_on_stored_array": "DICOM pixel decoding and stacking only",
            "source_motion_correction": "UNKNOWN",
            "series_completeness": "not independently established",
            "affine_lps": aff.tolist() if aff is not None else None,
            "geometry_issue": geometry_issue,
            "planes": rows,
        }
        if embed:
            info["image_embedding"] = volume_embedding(
                samples, rows, aff, stage, device
            )
        if embed_projection:
            from embed_ct_projections import DEFAULT, embed_projections

            info["projection_embedding"] = embed_projections(
                samples,
                rows,
                stage,
                device,
                checkpoint=projection_checkpoint or DEFAULT,
            )
        del samples
        (stage / "manifest.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        os.rename(stage, output)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dicom-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--series-uid")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--embed-chest", action="store_true")
    group.add_argument("--embed-projections", action="store_true")
    p.add_argument(
        "--projection-checkpoint",
        type=Path,
        help="Weights for the native projection encoder",
    )
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    report = ingest(
        a.dicom_dir,
        a.output_dir,
        a.series_uid,
        a.embed_chest,
        a.device,
        a.embed_projections,
        a.projection_checkpoint,
    )
    print(
        json.dumps(
            {k: report[k] for k in ("input_domain", "shape", "dtype", "array_sha256")}
        )
    )
