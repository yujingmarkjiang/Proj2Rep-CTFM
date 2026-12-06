#!/usr/bin/env python3
'Verify public TCGA lung clinical PFT releases and link patients to native CT.'

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/tcga_pft_clinical"
PROCESSED = ROOT / "data/processed/tcga_pft_clinical"
COMMIT = "b07a06d177d5985a9d616f10f680f25e979e81a4"
STUDIES = {"luad_tcga": 522, "lusc_tcga": 504}
PRE_RATIO = "FEV1_FVC_RATIO_PREBRONCHOLIATOR"
POST_RATIO = "FEV1_FVC_RATIO_POSTBRONCHOLIATOR"
PRE_FEV1 = "FEV1_PERCENT_REF_PREBRONCHOLIATOR"
POST_FEV1 = "FEV1_PERCENT_REF_POSTBRONCHOLIATOR"
FORM_URL = (
    "https://gdc.cancer.gov/system/files/public/file/LUAD%20Enrollment%20Form.pdf"
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fetch_file(url, path, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return {
        "path": str(path.relative_to(ROOT)),
        "url": url,
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def acquire_sources(download):
    files, frames = [], {}
    for study, expected_patients in STUDIES.items():
        base = f"https://raw.githubusercontent.com/cBioPortal/datahub/{COMMIT}/public/{study}/"
        directory = RAW / study
        pointer_path = directory / "data_clinical_patient.lfs.txt"
        files.append(
            fetch_file(base + "data_clinical_patient.txt", pointer_path, download)
        )
        pointer = pointer_path.read_text()
        oid = re.search(r"^oid sha256:([a-f0-9]{64})$", pointer, re.MULTILINE)
        size = re.search(r"^size (\d+)$", pointer, re.MULTILINE)
        if (
            not oid
            or not size
            or not pointer.startswith("version https://git-lfs.github.com/spec/v1")
        ):
            raise ValueError("Expected the pinned Git LFS pointer")
        actual = directory / "data_clinical_patient.txt"
        info = fetch_file(
            f"https://media.githubusercontent.com/media/cBioPortal/datahub/{COMMIT}/public/{study}/data_clinical_patient.txt",
            actual,
            download,
        )
        if info["sha256"] != oid.group(1) or info["bytes"] != int(size.group(1)):
            raise ValueError("Clinical payload differs from pinned LFS oid/size")
        files.append({**info, "LFS_oid_verified": True, "LFS_size_verified": True})
        files.append(
            fetch_file(base + "meta_study.txt", directory / "meta_study.txt", download)
        )
        files.append(fetch_file(base + "LICENSE", directory / "LICENSE", download))
        frame = pd.read_csv(
            actual, sep="\t", comment="#", dtype=str, keep_default_na=False
        )
        if frame.shape != (expected_patients, 79) or not {
            "PATIENT_ID",
            PRE_RATIO,
            POST_RATIO,
            PRE_FEV1,
            POST_FEV1,
        }.issubset(frame.columns):
            raise ValueError("Unexpected pinned study shape/schema")
        if frame.PATIENT_ID.duplicated().any():
            raise ValueError("Duplicate clinical patient IDs")
        frames[study] = frame
    form_path = RAW / "LUAD_Enrollment_Form.pdf"
    files.append(fetch_file(FORM_URL, form_path, download))
    if not form_path.read_bytes().startswith(b"%PDF-"):
        raise ValueError("Enrollment form is not a PDF")
    return files, frames


def numeric(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def percent_status(value, upper=100):
    value = numeric(value)
    if value is None:
        return None, "missing_or_nonnumeric"
    if value <= 0:
        return None, "invalid_nonpositive"
    if value <= 1:
        return None, "ambiguous_fraction_or_invalid_percent_no_rescaling"
    if value <= 5:
        return None, "questionable_tiny_percent_or_volume_entry_no_rescaling"
    if value > upper:
        return None, "invalid_above_bound"
    return value, "valid_percent_strict"


def smoking_status(code):
    
    code = numeric(code)
    return (
        "never"
        if code == 1
        else "current"
        if code == 2
        else "former"
        if code in (3, 4, 5)
        else "unknown"
    )


def prepare_record(row, study):
    pre_ratio, pre_status = percent_status(row.get(PRE_RATIO))
    post_ratio, post_status = percent_status(row.get(POST_RATIO))
    pre_fev1, pre_fev1_status = percent_status(row.get(PRE_FEV1), upper=200)
    post_fev1, post_fev1_status = percent_status(row.get(POST_FEV1), upper=200)
    age = numeric(row.get("AGE"))
    if age is not None and not 18 <= age <= 120:
        age = None
    sex = str(row.get("SEX", "")).strip().lower()
    pack_years = numeric(row.get("SMOKING_PACK_YEARS"))
    if pack_years is not None and pack_years < 0:
        pack_years = None
    return {
        "patient_id": row["PATIENT_ID"],
        "study": study,
        "source": "TCGA_PFT",
        "source_detail": "TCGA_cBioPortal_pinned_public_clinical",
        "cohort": study,
        "task": "copd",
        "cohort_role": "new_source_candidate_not_assigned_to_old_splits",
        "features": {
            "age_years": age,
            "female": int(sex == "female") if sex in ("male", "female") else None,
            "smoking_status": smoking_status(
                row.get("TOBACCO_SMOKING_HISTORY_INDICATOR")
            ),
            "pack_years": pack_years,
            "pre_fev1_percent_predicted": pre_fev1,
            "pre_fev1_fvc": pre_ratio / 100 if pre_ratio is not None else None,
            "pre_fev1_ml": None,
            "pre_fvc_ml": None,
            "pre_pef_ml_s": None,
            "pre_fef257_ml_s": None,
            "height_cm": None,
            "bmi": None,
        },
        "label": int(post_ratio < 70) if post_ratio is not None else None,
        "target": {
            "post_fev1_fvc": post_ratio / 100 if post_ratio is not None else None,
            "post_fev1_percent_predicted": post_fev1,
        },
        "raw_pft": {
            key: row.get(key)
            for key in [
                "PULMONARY_FUNCTION_TEST_INDICATOR",
                PRE_RATIO,
                POST_RATIO,
                PRE_FEV1,
                POST_FEV1,
            ]
        },
        "quality": {
            "pre_ratio_status": pre_status,
            "post_ratio_status": post_status,
            "pre_fev1_percent_status": pre_fev1_status,
            "post_fev1_percent_status": post_fev1_status,
            "spirometry_quality_grade": None,
            "ratio_unit": "percent per source enrollment form",
            "ratio_rule": "accept only5<source_percent<=100; divide100, never infer fraction units",
            "ct_pft_timing_verified": False,
        },
        "label_scope": "Recorded post-bronchodilator FEV1/FVC<0.70 in a lung-cancer source; not adjudicated clinical COPD or population screening",
        "eligible_post_ratio": post_ratio is not None,
        "eligible_pre_post_ratio": pre_ratio is not None and post_ratio is not None,
        "ct_series": [],
    }


def match_native_ct(records):
    from idc_index import IDCClient

    client = IDCClient()
    index = client.index
    selection = index[
        (index.collection_id.isin(["tcga_luad", "tcga_lusc"]))
        & (index.Modality == "CT")
        & index.analysis_result_id.isna()
        & (index.instanceCount >= 40)
    ].copy()
    
    selection = selection.sort_values(
        ["collection_id", "PatientID", "StudyInstanceUID", "SeriesInstanceUID"]
    )
    by_patient = {patient: frame for patient, frame in selection.groupby("PatientID")}
    columns = [
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SeriesDescription",
        "StudyDate",
        "SeriesDate",
        "instanceCount",
        "series_size_MB",
        "license_short_name",
        "series_aws_url",
    ]
    for record in records:
        frame = by_patient.get(record["patient_id"])
        if frame is not None:
            record["ct_series"] = json.loads(frame[columns].to_json(orient="records"))
        record["has_native_ct_candidate"] = bool(record["ct_series"])
    path = ROOT / "data/manifests/tcga_pft_native_ct_candidates.csv"
    selection.to_csv(path, index=False)
    return {
        "selection_path": str(path.relative_to(ROOT)),
        "selection_sha256": sha(path),
        "selection_rule": "IDC native CT,>=40instances,TCGA-LUAD/LUSC; patient barcode linkage only, timing not established",
        "native_ct_patients_by_collection": selection.groupby("collection_id")
        .PatientID.nunique()
        .to_dict(),
        "native_ct_series_by_collection": selection.groupby("collection_id")
        .size()
        .to_dict(),
        "all_candidate_ct_series": len(selection),
        "images_downloaded": False,
    }


def summarize(records):
    return {
        "patients": len(records),
        "raw_numeric_pre_ratios": sum(
            numeric(r["raw_pft"][PRE_RATIO]) is not None for r in records
        ),
        "raw_numeric_post_ratios": sum(
            numeric(r["raw_pft"][POST_RATIO]) is not None for r in records
        ),
        "strict_pre_ratios": sum(
            r["features"]["pre_fev1_fvc"] is not None for r in records
        ),
        "strict_post_ratios": sum(r["eligible_post_ratio"] for r in records),
        "strict_both_pre_post_ratios": sum(
            r["eligible_pre_post_ratio"] for r in records
        ),
        "strict_pre_fev1_percent": sum(
            r["features"]["pre_fev1_percent_predicted"] is not None for r in records
        ),
        "native_ct_linked_patients": sum(
            r.get("has_native_ct_candidate", False) for r in records
        ),
        "native_ct_linked_strict_post_ratio": sum(
            r.get("has_native_ct_candidate", False) and r["eligible_post_ratio"]
            for r in records
        ),
        "native_ct_linked_strict_pre_post_ratio": sum(
            r.get("has_native_ct_candidate", False) and r["eligible_pre_post_ratio"]
            for r in records
        ),
        "post_ratio_quality_status": dict(
            Counter(r["quality"]["post_ratio_status"] for r in records)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--skip-ct-index", action="store_true")
    args = parser.parse_args()
    files, frames = acquire_sources(args.download)
    records = [
        prepare_record(row, study)
        for study, frame in frames.items()
        for row in frame.to_dict("records")
    ]
    if len({r["patient_id"] for r in records}) != len(records):
        raise ValueError("Patient barcodes overlap across studies")
    ct = match_native_ct(records) if not args.skip_ct_index else {"not_queried": True}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    outputs = {}
    groups = {
        "all_pft_records": records,
        "pft_records": [r for r in records if r["eligible_post_ratio"]],
        "pre_post_bd_candidates": [r for r in records if r["eligible_pre_post_ratio"]],
        "ct_post_bd_candidates": [
            r
            for r in records
            if r["eligible_post_ratio"] and r.get("has_native_ct_candidate", False)
        ],
    }
    for name, rows in groups.items():
        path = PROCESSED / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
        )
        outputs[name] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "patients": len(rows),
        }
    report = {
        "status": "passed",
        "prepared_utc": datetime.now(UTC).isoformat(),
        "source_commit": COMMIT,
        "script_sha256": sha(__file__),
        "sources": files,
        "LFS_payloads_hash_and_size_verified": True,
        "summary": summarize(records),
        "by_study": {
            study: summarize([r for r in records if r["study"] == study])
            for study in STUDIES
        },
        "processed": outputs,
        "CT_matching": ct,
        "input_allowlist": [
            "age_years",
            "female",
            "smoking_status",
            "pack_years",
            "pre_fev1_percent_predicted",
            "pre_fev1_fvc",
        ],
        "ratio_percent_source": {
            "url": FORM_URL,
            "page": 4,
            "NCI_CDE_pre": 3302955,
            "NCI_CDE_post": 3302956,
        },
        "units_policy": "Strict5<percent<=100; source fractional-looking, tiny,zero,and>100 ratios excluded, no guessed rescaling; rawstrings preserved",
        "terms": "Per-study LICENSE identifies Broad Institute GDAC TCGA Analysis Pipeline License; not generic CC-BY or CC0. Preserve study notices/upstream terms and obey GDC public-data acknowledgement/no-reidentification policies.",
        "GDC_data_policy": "https://gdc.cancer.gov/access-data/data-access-policies",
        "limitations": [
            "Lung-cancer cohort with selected/missing PFTs, not representative COPD screening",
            "No absolute FVC/FEV1 or spirometry quality grades",
            "Barcode-linked CT is not verified contemporaneous/preoperative; no exact PFT dates supplied",
            "No image bulk downloaded and no old training/validation/test partition modified",
            "Missing post measurements never labelled negative",
        ],
    }
    write_json(ROOT / "data/manifests/tcga_pft_clinical.json", report)
    write_json(
        ROOT / "results/data_expansion/tcga_pft_clinical_validation.json", report
    )
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "by_study": report["by_study"],
                "CT_matching": ct,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
