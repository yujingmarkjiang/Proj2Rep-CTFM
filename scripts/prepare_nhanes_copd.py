#!/usr/bin/env python3
'Acquire CDC NHANES and prepare a strictly pre-BD prediction task.'

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CYCLES = (
    {"year": 2007, "cycle": "2007-2008", "suffix": "E", "split": "train"},
    {"year": 2009, "cycle": "2009-2010", "suffix": "F", "split": "validation"},
    {"year": 2011, "cycle": "2011-2012", "suffix": "G", "split": "test"},
)
TABLE_COLUMNS = {
    "SPX": (
        "SEQN",
        "SPXNSTAT",
        "SPXBSTAT",
        "SPDBRONC",
        "SPXNFVC",
        "SPXNFEV1",
        "SPXNPEF",
        "SPXNF257",
        "SPXNQFVC",
        "SPXNQFV1",
        "SPXBFVC",
        "SPXBFEV1",
        "SPXBQFVC",
        "SPXBQFV1",
    ),
    "DEMO": (
        "SEQN",
        "RIDAGEYR",
        "RIAGENDR",
        "RIDRETH1",
        "WTMEC2YR",
        "SDMVSTRA",
        "SDMVPSU",
    ),
    "SMQ": ("SEQN", "SMQ020", "SMQ040"),
    "BMX": ("SEQN", "BMXHT", "BMXBMI"),
}
FEATURE_COLUMNS = (
    "age_years",
    "female",
    "smoking_status",
    "height_cm",
    "bmi",
    "pre_fev1_ml",
    "pre_fvc_ml",
    "pre_fev1_fvc",
    "pre_pef_ml_s",
    "pre_fef257_ml_s",
)
ACCEPTED_QUALITY = {"A", "B"}
XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def quality_code(value) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="strict")
    return value.strip() if isinstance(value, str) and value.strip() else None


def smoking_status(smq020, smq040) -> str:
    """CDC 100-cigarette lifetime and current-frequency definitions."""
    ever, current = number(smq020), number(smq040)
    if ever == 2:
        return "never"
    if ever == 1 and current in (1, 2):
        return "current"
    if ever == 1 and current == 3:
        return "former"
    return "unknown"


def validate_xpt(path: Path, table: str) -> pd.DataFrame:
    with path.open("rb") as handle:
        if not handle.read(80).startswith(XPT_MAGIC):
            raise ValueError(f"Not a SAS transport file (possibly HTML): {path.name}")
    frame = pd.read_sas(path, format="xport", encoding="utf-8")
    absent = set(TABLE_COLUMNS[table]) - set(frame.columns)
    if absent:
        raise ValueError(f"Missing required {table} columns: {sorted(absent)}")
    if frame.SEQN.isna().any() or frame.SEQN.duplicated().any():
        raise ValueError(f"Missing/duplicate participant identifiers in {path.name}")
    if not (frame.SEQN == frame.SEQN.round()).all():
        raise ValueError(f"Noninteger participant identifiers in {path.name}")
    return frame


def source_url(cycle: dict, table: str, extension: str) -> str:
    return (
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle['year']}/DataFiles/"
        f"{table}_{cycle['suffix']}.{extension}"
    )


def acquire_one(cycle: dict, table: str, raw_dir: Path, offline: bool) -> dict:
    folder = raw_dir / cycle["cycle"]
    folder.mkdir(parents=True, exist_ok=True)
    receipt = {"cycle": cycle["cycle"], "table": table}
    for extension in ("xpt", "htm"):
        url = source_url(cycle, table, extension)
        destination = folder / f"{table}_{cycle['suffix']}.{extension}"

        def validate(path: Path, file_extension: str = extension):
            if file_extension == "xpt":
                return validate_xpt(path, table)
            body = path.read_text(encoding="utf-8-sig")
            if "SEQN" not in body or f"{table}_{cycle['suffix']}" not in body:
                raise ValueError(f"Unexpected CDC documentation: {path.name}")
            return None

        valid_existing = False
        if destination.exists():
            try:
                validate(destination)
                valid_existing = True
            except (ValueError, OSError):
                if offline:
                    raise
        if not valid_existing:
            if offline:
                raise FileNotFoundError(destination)
            partial = destination.with_suffix(destination.suffix + ".part")
            for attempt in range(3):
                try:
                    response = requests.get(url, timeout=(20, 90))
                    response.raise_for_status()
                    hostname = urlparse(response.url).hostname or ""
                    if hostname != "cdc.gov" and not hostname.endswith(".cdc.gov"):
                        raise ValueError("Unexpected non-CDC download redirect")
                    partial.write_bytes(response.content)
                    validate(partial)
                    partial.replace(destination)
                    break
                except (requests.RequestException, ValueError, OSError):
                    partial.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        receipt[extension] = {
            "path": str(destination.resolve()),
            "source_url": url,
            "sha256": digest(destination),
            "bytes": destination.stat().st_size,
            "validation": "SAS_header_parse_required_columns_unique_ids"
            if extension == "xpt"
            else "CDC_codebook_identity",
        }
        if extension == "xpt":
            receipt["rows"] = len(validate_xpt(destination, table))
    return receipt


def protocol() -> dict:
    return {
        "version": 1,
        "task": "post_bd_obstruction",
        "population": "NHANES ages 40-79 selected for and completing bronchodilator testing",
        "endpoint": "SPXBFEV1/SPXBFVC < 0.70",
        "eligibility": {
            "age_min": 40,
            "age_max": 79,
            "SPDBRONC": 1,
            "SPXNSTAT": 1,
            "SPXBSTAT": 1,
            "all_four_fvc_fev1_quality_codes": ["A", "B"],
            "volumes": "finite; 0 < FEV1 <= FVC in both examinations",
        },
        "split_by_cycle": {cycle["cycle"]: cycle["split"] for cycle in CYCLES},
        "input_feature_allowlist": list(FEATURE_COLUMNS),
        "missing_optional_covariates": "preserve null/unknown; fit imputation on train only",
        "prohibited_inputs": [
            "all post-bronchodilator measurements",
            "post-bronchodilator quality",
            "target",
            "label",
            "cycle",
            "split",
            "patient identifier",
            "survey design",
        ],
        "test_policy": "No test performance or outcome-distribution-based model selection",
        "weight_policy": (
            "Preserve WTMEC2YR and design variables. Weighting this selected verified "
            "subgroup does not estimate population COPD prevalence or correct verification bias."
        ),
        "not_estimated": [
            "clinical COPD diagnosis",
            "population screening performance",
            "longitudinal progression",
            "exacerbations",
            "CT COPD accuracy",
        ],
        "CT_available": False,
    }


def join_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    joined = tables["SPX"][list(TABLE_COLUMNS["SPX"])].copy()
    for table in ("DEMO", "SMQ", "BMX"):
        frame = tables[table][list(TABLE_COLUMNS[table])]
        if frame.SEQN.duplicated().any():
            raise ValueError(f"Duplicate participants in {table}")
        joined = joined.merge(frame, on="SEQN", how="left", validate="one_to_one")
    return joined


def exclusion_reason(row: dict) -> str | None:
    age = number(row.get("RIDAGEYR"))
    if age is None or not 40 <= age <= 79:
        return "outside_age_40_79_or_missing"
    if number(row.get("SPXNSTAT")) != 1:
        return "pre_exam_not_complete"
    if number(row.get("SPDBRONC")) != 1:
        return "not_selected_for_bronchodilator"
    if number(row.get("SPXBSTAT")) != 1:
        return "post_exam_not_complete_or_missing"
    for prefix in ("N", "B"):
        if any(
            quality_code(row.get(f"SPX{prefix}{suffix}")) not in ACCEPTED_QUALITY
            for suffix in ("QFVC", "QFV1")
        ):
            return "pre_quality_below_AB" if prefix == "N" else "post_quality_below_AB"
        fev1, fvc = (
            number(row.get(f"SPX{prefix}FEV1")),
            number(row.get(f"SPX{prefix}FVC")),
        )
        if fev1 is None or fvc is None or not 0 < fev1 <= fvc:
            return (
                "invalid_or_missing_pre_volumes"
                if prefix == "N"
                else "invalid_or_missing_post_volumes"
            )
    if number(row.get("RIAGENDR")) not in (1, 2):
        return "missing_recorded_sex"
    return None


def make_record(row: dict, cycle: dict) -> dict:
    reason = exclusion_reason(row)
    if reason:
        raise ValueError(f"Ineligible record: {reason}")
    pre_fev1, pre_fvc = float(row["SPXNFEV1"]), float(row["SPXNFVC"])
    post_fev1, post_fvc = float(row["SPXBFEV1"]), float(row["SPXBFVC"])
    features = {
        "age_years": int(row["RIDAGEYR"]),
        "female": int(row["RIAGENDR"] == 2),
        "smoking_status": smoking_status(row.get("SMQ020"), row.get("SMQ040")),
        "height_cm": number(row.get("BMXHT")),
        "bmi": number(row.get("BMXBMI")),
        "pre_fev1_ml": pre_fev1,
        "pre_fvc_ml": pre_fvc,
        "pre_fev1_fvc": pre_fev1 / pre_fvc,
        "pre_pef_ml_s": number(row.get("SPXNPEF")),
        "pre_fef257_ml_s": number(row.get("SPXNF257")),
    }
    assert set(features) == set(FEATURE_COLUMNS)
    return {
        "patient_id": f"NHANES_{cycle['cycle'].replace('-', '_')}_{int(row['SEQN'])}",
        "source": "CDC_NHANES",
        "source_seqn": int(row["SEQN"]),
        "cycle": cycle["cycle"],
        "split": cycle["split"],
        "task": "post_bd_obstruction",
        "features": features,
        "label": int(post_fev1 / post_fvc < 0.70),
        "target": {
            "post_fev1_ml": post_fev1,
            "post_fvc_ml": post_fvc,
            "post_fev1_fvc": post_fev1 / post_fvc,
        },
        "quality": {
            "pre_fvc": quality_code(row["SPXNQFVC"]),
            "pre_fev1": quality_code(row["SPXNQFV1"]),
            "post_fvc": quality_code(row["SPXBQFVC"]),
            "post_fev1": quality_code(row["SPXBQFV1"]),
            "selected_bd": 1,
            "pre_status": 1,
            "post_status": 1,
        },
        "survey": {
            "mec_weight_2yr": number(row.get("WTMEC2YR")),
            "stratum": number(row.get("SDMVSTRA")),
            "psu": number(row.get("SDMVPSU")),
        },
        "audit_demographics": {"race_ethnicity_code": number(row.get("RIDRETH1"))},
        "ct_available": False,
    }


def prepare_cycle(cycle: dict, raw_dir: Path) -> tuple[list[dict], dict, list[dict]]:
    tables = {
        name: validate_xpt(
            raw_dir / cycle["cycle"] / f"{name}_{cycle['suffix']}.xpt", name
        )
        for name in TABLE_COLUMNS
    }
    joined = join_tables(tables)
    rows = joined.to_dict(orient="records")
    records, audit = [], []
    reasons: dict[str, int] = {}
    for row in rows:
        reason = exclusion_reason(row)
        audit.append(
            {
                "cycle": cycle["cycle"],
                "source_seqn": int(row["SEQN"]),
                "eligible": reason is None,
                "first_exclusion_reason": reason,
                "selected_bd": number(row.get("SPDBRONC")),
                "pre_status": number(row.get("SPXNSTAT")),
                "post_status": number(row.get("SPXBSTAT")),
            }
        )
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            records.append(make_record(row, cycle))
    records.sort(key=lambda record: record["source_seqn"])
    counts = {
        "cycle": cycle["cycle"],
        "split": cycle["split"],
        "source_spx_rows": len(rows),
        "eligible_patients": len(records),
        "first_exclusion_counts": reasons,
        "missing_predictor_counts": {
            key: sum(
                r["features"][key] is None or r["features"][key] == "unknown"
                for r in records
            )
            for key in FEATURE_COLUMNS
        },
    }
    if cycle["split"] != "test":
        counts["label_counts"] = {
            str(label): sum(r["label"] == label for r in records) for label in (0, 1)
        }
    else:
        counts["test_label_summary_withheld"] = True
    return records, counts, audit


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir", type=Path, default=ROOT / "data/raw/public/nhanes_spiro"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/processed/nhanes_copd"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/manifests/nhanes_copd.json"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    locked = args.output_dir / "protocol.json"
    config = protocol()
    if locked.exists() and json.loads(locked.read_text()) != config:
        raise ValueError("Existing cohort protocol differs; use a new output directory")
    write_json(locked, config)
    jobs = [(cycle, table) for cycle in CYCLES for table in TABLE_COLUMNS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(
            pool.map(lambda job: acquire_one(*job, args.raw_dir, args.offline), jobs)
        )
    all_records, summaries, audits, outputs = [], [], [], {}
    for cycle in CYCLES:
        records, summary, audit = prepare_cycle(cycle, args.raw_dir)
        if not records:
            raise ValueError(f"No eligible records in {cycle['cycle']}")
        path = args.output_dir / f"{cycle['split']}.jsonl"
        write_jsonl(path, records)
        outputs[cycle["split"]] = {
            "path": str(path.resolve()),
            "sha256": digest(path),
            "rows": len(records),
        }
        all_records.extend(records)
        summaries.append(summary)
        audits.extend(audit)
    ids = [r["patient_id"] for r in all_records]
    if len(ids) != len(set(ids)):
        raise ValueError("Overlapping participant IDs across cycle partitions")
    all_path, audit_path = (
        args.output_dir / "all_records.jsonl",
        args.output_dir / "cohort_audit.jsonl",
    )
    write_jsonl(all_path, all_records)
    write_jsonl(audit_path, audits)
    manifest = {
        "status": "verified_public_data_prepared_no_model_performance_evaluated",
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "script_sha256": digest(Path(__file__)),
        "protocol": config,
        "protocol_sha256": digest(locked),
        "source_files": receipts,
        "splits": outputs,
        "cycle_summaries": summaries,
        "all_records": {
            "path": str(all_path.resolve()),
            "sha256": digest(all_path),
            "rows": len(all_records),
        },
        "cohort_audit": {
            "path": str(audit_path.resolve()),
            "sha256": digest(audit_path),
            "rows": len(audits),
        },
        "source_validation": (
            "Official CDC HTTPS URLs; parsed SAS transport and required fields; local SHA256. "
            "Provider checksum is not advertised and is not claimed."
        ),
        "limitations": [
            "BD testing selected using low pre-BD ratio/LLN and clinical safety criteria",
            "Post-BD missingness is not a negative outcome; verification and completion selection persist",
            "Measured same-assessment obstruction is not adjudicated clinical COPD",
            "No raw CT or longitudinal clinical outcomes in this acquired release",
            "MEC weights do not repair selective BD verification or yield population COPD prevalence",
            "Later-cycle test is temporal held-out same-survey evaluation, not independent clinical validation",
        ],
    }
    write_json(args.manifest, manifest)
    print(json.dumps({"manifest": str(args.manifest), "cycles": summaries}, indent=2))


if __name__ == "__main__":
    main()
