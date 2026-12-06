#!/usr/bin/env python3
"""Prepare public GEO fibrosis clinical metadata without downloading expression data."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public/geo_fibrosis_clinical"
OUT = ROOT / "data/processed/geo_fibrosis_clinical"
MONTHS = {"Baseline": 0, "4mo": 4, "8mo": 8, "12mo": 12}
FVC_UNIT_SOURCE = "https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2014.00056/full"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    if value is None or str(value).strip().upper() in {"", "NA", "N/A", "NAN"}:
        return None
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("Nonfinite clinical measurement")
    return result


def parse_soft(path):
    text = Path(path).read_text()
    if not text.startswith("^SERIES = ") or "!sample_table_begin" in text.lower():
        raise ValueError(
            "Expected GEO brief SOFT clinical metadata without expression tables"
        )
    rows = []
    for block in text.split("^SAMPLE = ")[1:]:
        row = {"sample_accession": block.splitlines()[0].strip(), "characteristics": {}}
        for line in block.splitlines():
            if line.startswith("!Sample_title = "):
                row["title"] = line.split(" = ", 1)[1]
            elif line.startswith("!Sample_source_name_ch1 = "):
                row["sample_source"] = line.split(" = ", 1)[1]
            elif line.startswith("!Sample_characteristics_ch1 = "):
                key, value = line.split(" = ", 1)[1].split(": ", 1)
                if key in row["characteristics"]:
                    raise ValueError("Duplicate clinical metadata key")
                row["characteristics"][key] = value
        rows.append(row)
    if not rows or len({r["sample_accession"] for r in rows}) != len(rows):
        raise ValueError("Missing/duplicate GEO sample accessions")
    return rows


def prepare_comet(rows):
    """Baseline + future FVC; raw litres follow published COMET cohort protocol."""
    groups = defaultdict(list)
    for row in rows:
        c = row["characteristics"]
        if c["follow-up time"] not in MONTHS:
            raise ValueError("Unexpected nominal COMET follow-up time")
        groups[c["comet_id"]].append(row)
    records, excluded, target_missing, flags = [], [], [], []
    for comet_id, samples in sorted(groups.items()):
        visits = {}
        for sample in samples:
            month = MONTHS[sample["characteristics"]["follow-up time"]]
            if month in visits:
                raise ValueError("Duplicate patient/visit requires explicit resolution")
            visits[month] = sample
        if 0 not in visits:
            excluded.append(
                {
                    "source_patient_id": comet_id,
                    "reason": "no released baseline visit",
                    "source_samples": [r["sample_accession"] for r in samples],
                    "age_values": sorted(
                        {r["characteristics"].get("age") for r in samples}
                    ),
                }
            )
            continue
        baseline = visits[0]
        c = baseline["characteristics"]
        fvc, fvc_pp, age = (
            number(c.get("fvc_raw")),
            number(c.get("fvc_pp")),
            number(c.get("age")),
        )
        if fvc is None or fvc_pp is None:
            excluded.append(
                {
                    "source_patient_id": comet_id,
                    "reason": "baseline FVC missing",
                    "source_samples": [r["sample_accession"] for r in samples],
                }
            )
            continue
        if (
            not 0.1 < fvc < 10
            or not 0 < fvc_pp < 200
            or age is None
            or not 18 <= age <= 100
        ):
            raise ValueError(f"Implausible released baseline: {comet_id}")
        if c["gender"] not in {"M", "F"} or c.get("smoker") not in {"0", "1"}:
            raise ValueError("Unknown released sex/ever-smoking coding")
        targets = []
        for month, sample in sorted(visits.items()):
            if month == 0:
                continue
            clinical = sample["characteristics"]
            target_fvc = number(clinical.get("fvc_raw"))
            if target_fvc is None:
                target_missing.append(
                    {
                        "source_patient_id": comet_id,
                        "month": month,
                        "source_sample": sample["sample_accession"],
                        "reason": "future FVC missing",
                    }
                )
                continue
            if not 0.1 < target_fvc < 10:
                raise ValueError("Implausible future raw FVC")
            targets.append(
                {
                    "month": month,
                    "week": month * 52 / 12,
                    "elapsed_years": month / 12,
                    "fvc_ml": target_fvc * 1000,
                    "fvc_liters_source": target_fvc,
                    "fvc_percent_predicted": number(clinical.get("fvc_pp")),
                    "dlco_source_raw": number(clinical.get("dlco_raw")),
                    "dlco_percent_predicted": number(clinical.get("dlco_pp")),
                    "source_sample": sample["sample_accession"],
                }
            )
        if not targets:
            excluded.append(
                {"source_patient_id": comet_id, "reason": "no observed future FVC"}
            )
            continue
        patient_flags = []
        if age > 80:
            patient_flags.append(
                "Released age exceeds nominal COMET eligibility upper bound80; retained as plausible recorded value"
            )
            flags.append(
                {"source_patient_id": comet_id, "age": age, "reason": patient_flags[0]}
            )
        record = {
            "patient_id": f"GSE132607_COMET_{comet_id}",
            "source": "GEO_GSE132607",
            "cohort": "COMET_IPF_US",
            "source_patient_id": comet_id,
            "task": "fibrosis",
            "ct_available": False,
            "features_path": None,
            "ct_week": None,
            "timing_origin": "COMET clinical baseline visit, not a CT acquisition",
            "visit_time_precision": "nominal months; week=month*52/12 is an explicit approximation",
            "baseline_week": 0.0,
            "landmark_week": 0.0,
            "baseline_fvc_ml": fvc * 1000,
            "baseline_fvc_liters_source": fvc,
            "baseline_percent": fvc_pp,
            "baseline_age": age,
            "baseline_sex": "Male" if c["gender"] == "M" else "Female",
            "baseline_ever_smoker": int(c["smoker"]),
            "baseline_smoking_status": "Never smoked"
            if c["smoker"] == "0"
            else "Ever smoked (current/former unspecified)",
            "baseline_dlco_percent_predicted": number(c.get("dlco_pp")),
            "source_baseline_sample": baseline["sample_accession"],
            "baseline_source_rows": [baseline["sample_accession"]],
            "baseline_replicate_count": 1,
            "targets": targets,
            "source_progression_labels_do_not_use_as_inputs": {
                "fvc_decline_10": c.get("fvc_decline_10"),
                "dlco_decline_15": c.get("dlco_decline_15"),
            },
            "quality_flags": patient_flags,
            "compatibility_notes": [
                "No CT is released with these GEO metadata.",
                "Ever smoking cannot be relabeled as current or former smoking.",
                "Future FVC/DLCO and progression flags are outcomes, never prompt fields.",
            ],
        }
        records.append(record)
    return records, {
        "raw_samples": len(rows),
        "source_patient_id_count": len(groups),
        "eligible_longitudinal_patients": len(records),
        "future_fvc_targets": sum(len(r["targets"]) for r in records),
        "excluded_patients": excluded,
        "missing_future_fvc": target_missing,
        "quality_flags": flags,
    }


def prepare_imperial(rows):
    groups = defaultdict(list)
    for row in rows:
        match = re.fullmatch(r"(.+), Timepoint ([0-4])", row["title"])
        if not match:
            raise ValueError("Unrecognized Imperial sample time code")
        row = {
            **row,
            "source_patient_id": match[1],
            "transcriptome_timepoint_code": int(match[2]),
        }
        groups[match[1]].append(row)
    records = []
    followup_numeric = 0
    for patient, samples in sorted(groups.items()):
        baseline = [s for s in samples if s["transcriptome_timepoint_code"] == 0]
        if len(baseline) != 1:
            raise ValueError("Expected one released baseline per Imperial patient")
        sample, c = baseline[0], baseline[0]["characteristics"]
        followup_numeric += sum(
            number(s["characteristics"].get("fvc")) is not None
            for s in samples
            if s["transcriptome_timepoint_code"] > 0
        )
        records.append(
            {
                "patient_id": f"GSE93606_{patient}",
                "source": "GEO_GSE93606",
                "cohort": "Royal_Brompton_Imperial_UK",
                "ct_available": False,
                "source_baseline_sample": sample["sample_accession"],
                "diagnosis": c["disease state"],
                "age_years": number(c.get("age (years)")),
                "sex": c.get("gender"),
                "fvc_percent_predicted": number(c.get("fvc")),
                "dlco_percent_predicted": number(c.get("dlco")),
                "source_composite_end_point_raw": c.get("composite_end_point"),
                "source_followup_months_raw": number(c.get("survival (months)")),
                "label_status": "quarantined: series design says1event/2none, released IPF metadata uses0/1",
                "transcriptome_samples": [s["sample_accession"] for s in samples],
                "released_serial_fvc": False,
            }
        )
    if followup_numeric:
        raise ValueError(
            "Unexpected follow-up FVC release; revise baseline-only protocol"
        )
    return records, {
        "raw_samples": len(rows),
        "unique_baseline_patients": len(records),
        "IPF_patients": sum(
            r["diagnosis"] == "Idiopathic Pulmonary Fibrosis" for r in records
        ),
        "controls": sum(r["diagnosis"] == "control" for r in records),
        "numeric_followup_fvc_rows": followup_numeric,
        "baseline_fvc_present": sum(
            r["fvc_percent_predicted"] is not None for r in records
        ),
        "baseline_dlco_present": sum(
            r["dlco_percent_predicted"] is not None for r in records
        ),
        "IPF_raw_composite_label_counts": dict(
            Counter(
                r["source_composite_end_point_raw"]
                for r in records
                if r["diagnosis"] == "Idiopathic Pulmonary Fibrosis"
            )
        ),
        "composite_labels_released_for_training": False,
    }


def save_rows(path, rows):
    path.write_text(
        "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    comet_samples = parse_soft(RAW / "GSE132607_family_brief.soft")
    imperial_samples = parse_soft(RAW / "GSE93606_family_brief.soft")
    comet, comet_audit = prepare_comet(comet_samples)
    imperial, imperial_audit = prepare_imperial(imperial_samples)
    save_rows(OUT / "comet_longitudinal_fvc.jsonl", comet)
    save_rows(OUT / "imperial_baseline_clinical.jsonl", imperial)
    save_rows(OUT / "GSE132607_sample_metadata.jsonl", comet_samples)
    save_rows(OUT / "GSE93606_sample_metadata.jsonl", imperial_samples)
    report = {
        "status": "passed",
        "prepared_utc": datetime.now(UTC).isoformat(),
        "script_sha256": sha(__file__),
        "sources": {
            str(p.relative_to(ROOT)): sha(p) for p in RAW.glob("*") if p.is_file()
        },
        "COMET_GSE132607": comet_audit,
        "Imperial_GSE93606": imperial_audit,
        "FVC_units": {
            "GSE132607_fvc_raw": "liters according to the originating COMET cohort protocol",
            "fvc_ml_conversion": "source_fvc_raw*1000",
            "primary_unit_source": FVC_UNIT_SOURCE,
            "GSE93606_fvc": "%predicted only; no mL conversion",
        },
        "cross_cohort_overlap": "COMET US and Royal Brompton UK are separately described cohorts; globally linkable identities are unavailable. Do not assume absence of all cross-study overlap.",
        "training_split_status": "No train/validation/test assignment created; integrate under a new exploratory protocol. Old study partitions unchanged.",
        "outputs": {
            str(p.relative_to(ROOT)): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in OUT.glob("*.jsonl")
        },
    }
    (ROOT / "data/manifests/geo_fibrosis_clinical.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({"COMET": comet_audit, "Imperial": imperial_audit}, indent=2))


if __name__ == "__main__":
    main()
