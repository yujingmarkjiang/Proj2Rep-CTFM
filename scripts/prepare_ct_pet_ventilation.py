#!/usr/bin/env python3
'Acquire official CT/PET ventilation PFT metadata and a bounded paired-CT pilot.'

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/ct_pet_ventilation"
PROCESSED = ROOT / "data/processed/ct_pet_ventilation"
MANIFEST = ROOT / "data/manifests/ct_pet_ventilation_sources.json"
URLS = {
    "PFTdata.xlsx": "https://www.cancerimagingarchive.net/wp-content/uploads/PFTdata.xlsx",
    "image_manifest.tcia": "https://www.cancerimagingarchive.net/wp-content/uploads/CT-vs-PET-Ventilation-Imaging-manifest.tcia",
    "series_digest.xlsx": "https://www.cancerimagingarchive.net/wp-content/uploads/CT-vs-PET-Ventilation-Imaging-manifes-nbia-digest.xlsx",
    "collection.html": "https://www.cancerimagingarchive.net/collection/ct-vs-pet-ventilation-imaging/",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_files(download):
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, url in URLS.items():
        path = RAW / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(path)
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
        if path.suffix == ".xlsx" and path.read_bytes()[:2] != b"PK":
            raise ValueError("Expected XLSX ZIP header, not an HTML error")
        rows.append(
            {
                "path": str(path.relative_to(ROOT)),
                "url": url,
                "bytes": path.stat().st_size,
                "sha256": sha(path),
            }
        )
    return rows


def pft_records():
    frame = pd.read_excel(RAW / "PFTdata.xlsx", header=None)
    if (
        frame.shape != (30, 4)
        or frame.iloc[8, 2] != "FEV1% pred."
        or frame.iloc[8, 3] != "Volume (L)"
    ):
        raise ValueError(
            "Unexpected source PFT layout; manually review changed headers"
        )
    result = []
    for index in range(10, 30):
        subject = int(frame.iloc[index, 1])
        percent = frame.iloc[index, 2]
        volume = frame.iloc[index, 3]
        if not pd.isna(percent) and not 0 < float(percent) < 200:
            raise ValueError("Implausible reported FEV1 percent predicted")
        if not pd.isna(volume) and not 0 < float(volume) < 10:
            raise ValueError("Implausible reported PFT volume")
        result.append(
            {
                "patient_id": f"CT-PET-VI-{subject:02d}",
                "source_excel_row_1based": index + 1,
                "fev1_percent_predicted": None if pd.isna(percent) else float(percent),
                "reported_volume_l": None if pd.isna(volume) else float(volume),
                "reported_volume_semantics": "Source header Volume (L); likely FEV1 but not explicitly defined, never treated as FVC",
                "bronchodilator_status": None,
                "fvc_ml": None,
                "fev1_fvc": None,
                "copd_diagnosis_label": None,
                "source_population": "20 lung-cancer radiotherapy patients, cross-sectional PFT",
                "task_candidate": "auxiliary CT-to-FEV1-percent-predicted association; not COPD or FVC progression",
            }
        )
    if {r["patient_id"] for r in result} != {
        f"CT-PET-VI-{i:02d}" for i in range(1, 21)
    }:
        raise ValueError("Expected exactly20 unique subjects")
    return result


def choose_ct(records, patients):
    from idc_index import IDCClient

    client = IDCClient()
    index = client.index
    cohort = index[
        (index.collection_id == "ct_vs_pet_ventilation_imaging")
        & (index.Modality == "CT")
    ].copy()
    eligible = sorted(
        r["patient_id"]
        for r in records
        if r["fev1_percent_predicted"] is not None
        and r["reported_volume_l"] is not None
    )[:patients]
    selected = cohort[
        cohort.PatientID.isin(eligible)
        & cohort.SeriesDescription.str.contains(
            r"Thorax (?:Insp|Exp)", regex=True, na=False
        )
    ].copy()
    selected = selected.sort_values(
        ["PatientID", "SeriesDescription", "SeriesInstanceUID"]
    )
    if len(selected) != 2 * len(
        eligible
    ) or selected.SeriesInstanceUID.nunique() != len(selected):
        raise ValueError(
            "Each pilot patient must have exactly one inhale/exhale BHCT pair"
        )
    return client, selected


def pixel_record(path):
    import pydicom

    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array
    if pixels.ndim != 2 or not np.isfinite(pixels).all():
        raise ValueError(f"Invalid pixels: {path}")
    hu = pixels.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1)) + float(
        getattr(ds, "RescaleIntercept", 0)
    )
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
        "patient_id": str(ds.PatientID),
        "series_uid": str(ds.SeriesInstanceUID),
        "sop_uid": str(ds.SOPInstanceUID),
        "shape": list(pixels.shape),
        "hu_min": float(hu.min()),
        "hu_max": float(hu.max()),
        "position": [float(x) for x in ds.ImagePositionPatient],
        "orientation": [float(x) for x in ds.ImageOrientationPatient],
        "pixel_spacing": [float(x) for x in ds.PixelSpacing],
    }


def verify_images(selected, workers=16):
    root = RAW / "images" / "ct_vs_pet_ventilation_imaging"
    files = []
    expected = {}
    for _, row in selected.iterrows():
        directory = (
            root
            / row.PatientID
            / row.StudyInstanceUID
            / ("CT_" + row.SeriesInstanceUID)
        )
        current = sorted(p for p in directory.rglob("*") if p.is_file())
        if len(current) != int(row.instanceCount):
            raise ValueError(f"Instance count differs: {row.SeriesInstanceUID}")
        total = sum(p.stat().st_size for p in current)
        if total != round(float(row.series_size_MB) * 1e6):
            raise ValueError(f"IDC byte total differs: {row.SeriesInstanceUID}")
        files.extend(current)
        expected[row.SeriesInstanceUID] = row.PatientID
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(pixel_record, files))
    if len({r["sop_uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate SOP instances")
    for row in rows:
        if expected[row["series_uid"]] != row["patient_id"]:
            raise ValueError("DICOM patient/series mismatch")
    geometry = []
    for uid in expected:
        group = [r for r in rows if r["series_uid"] == uid]
        orientations = np.asarray([r["orientation"] for r in group])
        positions = np.asarray([r["position"] for r in group])
        normal = np.cross(orientations[0, :3], orientations[0, 3:])
        projected = np.sort(positions @ normal)
        steps = np.diff(projected)
        if (
            not np.allclose(orientations, orientations[0], atol=1e-5)
            or (steps <= 0).any()
        ):
            raise ValueError("Nonuniform orientations or duplicate slice positions")
        geometry.append(
            {
                "series_uid": uid,
                "instances": len(group),
                "median_slice_spacing_mm": float(np.median(steps)),
                "slice_spacing_regular": bool(
                    np.allclose(steps, np.median(steps), atol=0.01)
                ),
                "all_pixels_decoded": True,
            }
        )
    files_path = ROOT / "data/manifests/ct_pet_ventilation_pilot_files.jsonl"
    files_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return {
        "status": "passed",
        "patients": len({r["patient_id"] for r in rows}),
        "series": len(expected),
        "instances": len(rows),
        "bytes": sum(r["bytes"] for r in rows),
        "full_pixel_decode": True,
        "per_instance_sha256_manifest": str(files_path.relative_to(ROOT)),
        "per_instance_manifest_sha256": sha(files_path),
        "series_geometry": geometry,
        "remote_checks": "All series instance counts and byte totals match IDC; local per-file hashes recorded; not remote cryptographic verification",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-metadata", action="store_true")
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument("--pilot-patients", type=int, default=3)
    parser.add_argument("--max-gib", type=float, default=1)
    args = parser.parse_args()
    files = source_files(args.download_metadata)
    records = pft_records()
    digest = pd.read_excel(RAW / "series_digest.xlsx")
    if len(digest) != 119 or digest["Patient ID"].nunique() != 20:
        raise ValueError("Unexpected official imaging digest")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for record in records:
        subject_rows = digest[digest["Patient ID"] == record["patient_id"]]
        ages = subject_rows["Patient Age"].dropna().astype(str).unique().tolist()
        sexes = subject_rows["Patient Sex"].dropna().astype(str).unique().tolist()
        if len(ages) != 1 or len(sexes) != 1 or not ages[0].endswith("Y"):
            raise ValueError("Ambiguous patient-level age/sex in imaging digest")
        record["features"] = {
            "age_years": float(ages[0][:-1]),
            "female": int(sexes[0] == "F"),
        }
        record["task"] = "fev1_percent_predicted_auxiliary"
        record["available_ct_series"] = digest.loc[
            (digest["Patient ID"] == record["patient_id"]) & (digest.Modality == "CT"),
            ["Series Instance UID", "Series Description", "Image Count"],
        ].to_dict("records")
        native = {}
        for _, series in subject_rows[subject_rows.Modality == "CT"].iterrows():
            description = str(series["Series Description"])
            phase = (
                "inspiration"
                if "Thorax Insp" in description
                else "expiration"
                if "Thorax Exp" in description
                else None
            )
            if phase is not None:
                directory = (
                    RAW
                    / "images"
                    / "ct_vs_pet_ventilation_imaging"
                    / record["patient_id"]
                    / series["Study Instance UID"]
                    / ("CT_" + series["Series Instance UID"])
                )
                native[phase] = {
                    "series_uid": series["Series Instance UID"],
                    "directory": str(directory.relative_to(ROOT))
                    if directory.is_dir()
                    else None,
                }
        record["native_bhct"] = native
    (PROCESSED / "pft_records.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    )
    info = {
        "status": "metadata_validated",
        "prepared_utc": datetime.now(UTC).isoformat(),
        "collection": "CT-vs-PET-Ventilation-Imaging",
        "doi": "10.7937/3ppx-7s22",
        "license": "CC-BY-4.0",
        "files": files,
        "patients": len(records),
        "fev1_percent_predicted_available": sum(
            r["fev1_percent_predicted"] is not None for r in records
        ),
        "reported_volume_l_available": sum(
            r["reported_volume_l"] is not None for r in records
        ),
        "post_bronchodilator_status_available": False,
        "fvc_or_ratio_available": False,
        "processed_records": str((PROCESSED / "pft_records.jsonl").relative_to(ROOT)),
        "processed_records_sha256": sha(PROCESSED / "pft_records.jsonl"),
        "images_downloaded": False,
        "source_known_image_limits": {
            "CT-PET-VI-03": "BHCT little inhale/exhale motion",
            "CT-PET-VI-05": "different inhale/exhale slice counts",
            "CT-PET-VI-07": "4DCT inferior truncation; attenuationCT absent",
            "CT-PET-VI-11": "4DCT inferior truncation",
            "CT-PET-VI-15": "PET inferior truncation",
        },
        "limitations": [
            "Lung cancer population, not a COPD-only cohort",
            "Single cross-sectional PFT, no future FVC trajectory",
            "Volume(L) header lacks explicit physiological variable; retained verbatim",
            "PFT percent-predicted values are not COPD labels",
            "No spirometry quality grades or BD status provided",
        ],
    }
    if args.download_images or args.verify_images:
        client, selected = choose_ct(records, args.pilot_patients)
        estimated = round(selected.series_size_MB.sum() * 1e6)
        if estimated > args.max_gib * 1024**3:
            raise ValueError("Pilot exceeds hard image download budget")
        selection_path = ROOT / "data/manifests/ct_pet_ventilation_pilot_selection.csv"
        serialized = selected.to_csv(index=False)
        if selection_path.exists() and selection_path.read_text() != serialized:
            raise ValueError("Refusing to change existing pilot selection")
        selection_path.write_text(serialized)
        if args.download_images:
            client.download_from_selection(
                downloadDir=str(RAW / "images"),
                seriesInstanceUID=selected.SeriesInstanceUID.tolist(),
                analysis_results="exclude",
                quiet=True,
                show_progress_bar=False,
                use_s5cmd_sync=True,
            )
        verification = verify_images(selected)
        save(ROOT / "results/data_expansion/ct_pet_pilot_validation.json", verification)
        info.update(
            images_downloaded=True,
            pilot=verification,
            pilot_selection_sha256=sha(selection_path),
            pilot_selection_rule="First3 lexicographic IDs with both reported PFT values; native Thorax Insp/Exp BHCT pairs; retain source caveats",
        )
    save(MANIFEST, info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
