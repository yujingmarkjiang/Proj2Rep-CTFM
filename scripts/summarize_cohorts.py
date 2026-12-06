#!/usr/bin/env python3
"""Rebuild a source-scoped census without evaluating models or opening holdout rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path


def numeric_summary(values):
    values = list(values)
    present = sorted(
        float(v)
        for v in values
        if v is not None and str(v).strip() and math.isfinite(float(v))
    )
    if not present:
        return {
            "n": 0,
            "missing": len(values),
            "mean": None,
            "median": None,
            "q1": None,
            "q3": None,
            "min": None,
            "max": None,
        }

    def quantile(q):
        index = (len(present) - 1) * q
        lo = int(index)
        hi = min(lo + 1, len(present) - 1)
        return present[lo] + (present[hi] - present[lo]) * (index - lo)

    return {
        "n": len(present),
        "missing": len(values) - len(present),
        "mean": statistics.mean(present),
        "median": statistics.median(present),
        "q1": quantile(0.25),
        "q3": quantile(0.75),
        "min": present[0],
        "max": present[-1],
    }


def categorical_summary(values):
    values = list(values)
    counts = Counter(str(v) for v in values if v is not None and str(v).strip())
    return {
        "n": sum(counts.values()),
        "missing": len(values) - sum(counts.values()),
        "counts": dict(sorted(counts.items())),
    }


def identity_summary(rows, key="patient_id"):
    """Rows and independent source keys are separate; missing IDs are never zero people."""
    ids = [str(r[key]) for r in rows if r.get(key) is not None and str(r[key]).strip()]
    unique = set(ids)
    return {
        "rows": len(rows),
        "unique_patient_keys": len(unique) if ids else None,
        "missing_identity_rows": len(rows) - len(ids),
        "repeated_identity_rows": len(ids) - len(unique),
    }


def disk_inventory(root):
    if not root.exists():
        return {"present": False, "files": 0, "bytes": 0}
    count = total = 0
    for path in root.rglob("*"):
        if path.is_file():
            count += 1
            total += path.stat().st_size
    return {"present": True, "files": count, "bytes": total}


class Sources:
    def __init__(self, root):
        self.root = root
        self.receipts = {}

    def record(self, name):
        path = self.root / name
        if name not in self.receipts:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            self.receipts[name] = {
                "bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        return path

    def json(self, name):
        return json.loads(self.record(name).read_text())

    def jsonl(self, name):
        with self.record(name).open() as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def csv(self, name):
        with self.record(name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    def count_lines_only(self, name):
        with self.record(name).open("rb") as handle:
            return sum(bool(line.strip()) for line in handle)


def clinical_description(rows, nested=False):
    features = [r.get("features", {}) if nested else r for r in rows]
    age_key = "age_years" if nested else "baseline_age"
    result = {"age_years": numeric_summary(f.get(age_key) for f in features)}
    if nested:
        result["female_indicator"] = categorical_summary(
            f.get("female") for f in features
        )
        result["smoking_status"] = categorical_summary(
            f.get("smoking_status") for f in features
        )
        result["predictor_missing"] = {
            key: sum(f.get(key) is None for f in features)
            for key in sorted(set().union(*(f.keys() for f in features)))
        }
    else:
        result["sex"] = categorical_summary(f.get("baseline_sex") for f in features)
        result["smoking_status"] = categorical_summary(
            f.get("baseline_smoking_status") for f in features
        )
        result["baseline_fvc_ml"] = numeric_summary(
            f.get("baseline_fvc_ml") for f in features
        )
        result["baseline_fvc_percent_predicted"] = numeric_summary(
            f.get("baseline_percent") for f in features
        )
    return result


def trajectory_description(rows):
    targets = [t for r in rows for t in r.get("targets", [])]
    return {
        "patients": len({r["patient_id"] for r in rows}),
        "observed_future_fvc_targets": len(targets),
        "future_targets_per_patient": numeric_summary(
            len(r.get("targets", [])) for r in rows
        ),
        "future_fvc_ml": numeric_summary(t.get("fvc_ml") for t in targets),
        "elapsed_years": numeric_summary(t.get("elapsed_years") for t in targets),
        "targets_after_two_observations": sum(
            max(0, len(r.get("targets", [])) - 2) for r in rows
        ),
        "independence_unit": "patient; visits are correlated repeated outcomes",
    }


def aggregate_imaging(rows, file_records=None):
    result = {
        "patients": len({r["PatientID"] for r in rows}),
        "studies": len({r["StudyInstanceUID"] for r in rows}),
        "series": len({r["SeriesInstanceUID"] for r in rows}),
        "selected_instances": sum(int(r["instanceCount"]) for r in rows),
    }
    by_patient = {}
    for row in rows:
        by_patient.setdefault(row["PatientID"], row)
    result["demographic_scope"] = (
        "first selected DICOM series per source patient; deidentified DICOM age/sex"
    )
    ages = []
    for row in by_patient.values():
        value = row.get("PatientAge", "")
        try:
            ages.append(float(value[:-1]) if value.endswith("Y") else float(value))
        except (TypeError, ValueError):
            ages.append(None)
    result["age_years"] = numeric_summary(ages)
    result["sex"] = categorical_summary(
        r.get("PatientSex") for r in by_patient.values()
    )
    result["manufacturer_series_counts"] = dict(
        Counter(r.get("Manufacturer", "unknown") for r in rows)
    )
    if file_records is not None:
        result["manifest_instances"] = len(file_records)
        result["manifest_bytes"] = sum(r["bytes"] for r in file_records)
    return result


def build_report(root):
    sources = Sources(root)
    sources.record("scripts/summarize_cohorts.py")
    cohorts = []
    checks = []

    
    
    raw = sources.csv("data/raw/public/osic_fibrosis/train.csv")
    grouped = defaultdict(list)
    for row in raw:
        grouped[row["Patient"]].append(row)
    demo = sources.csv("data/raw/public/osic_fibrosis/test.csv")
    osic_files = sources.jsonl("data/manifests/osic_files.jsonl")
    dcms = [r for r in osic_files if r["path"].endswith(".dcm")]
    dcm_parts = Counter(r["path"].split("/")[0] for r in dcms)
    qa = sources.json("results/osic_features_20261114/manifest.json")
    protocol = sources.json("results/shared_lung_v1/data_protocol.json")
    prior_split_counts = {
        k: dict(v["patients_by_task"]) for k, v in protocol["files"].items()
    }
    current_train = sources.jsonl("data/processed/shared_lung_v1/train.jsonl")
    current_dev = sources.jsonl("data/processed/shared_lung_v1/validation.jsonl")
    fibrosis_train = [r for r in current_train if r["task"] == "fibrosis"]
    fibrosis_dev = [r for r in current_dev if r["task"] == "fibrosis"]
    for role in ["calibration", "stress_test", "temporal_test"]:
        expected = sum(prior_split_counts[role].values())
        actual = sources.count_lines_only(protocol["files"][role]["path"])
        checks.append(
            {"check": f"historical_{role}_line_count", "passed": expected == actual}
        )
    baseline = [min(rows, key=lambda r: float(r["Weeks"])) for rows in grouped.values()]
    pixel = sources.json("results/osic_download/dicom_pixel_diagnostics_summary.json")
    clinical = {
        "source_fvc_rows": len(raw),
        "source_patients": len(grouped),
        "distinct_patient_week_visits": len({(r["Patient"], r["Weeks"]) for r in raw}),
        "rows_per_patient": numeric_summary(map(len, grouped.values())),
        "visit_span_weeks": numeric_summary(
            max(float(r["Weeks"]) for r in rows) - min(float(r["Weeks"]) for r in rows)
            for rows in grouped.values()
        ),
        "baseline_age_years": numeric_summary(float(r["Age"]) for r in baseline),
        "baseline_sex": categorical_summary(r["Sex"] for r in baseline),
        "baseline_smoking_status": categorical_summary(
            r["SmokingStatus"] for r in baseline
        ),
        "missing_source_fields": {k: sum(not r.get(k) for r in raw) for k in raw[0]},
    }
    osic = {
        "source": "OSIC",
        "kind": "paired_CT_serial_FVC_development",
        "patients": len(grouped),
        "records": len(raw),
        "CT_patients": len(
            {r["path"].split("/")[1] for r in dcms if r["path"].startswith("train/")}
            & set(grouped)
        ),
        "serial_FVC_patients": sum(
            len({r["Weeks"] for r in rows}) > 1 for rows in grouped.values()
        ),
        "qualified_CT_patients": len(qa["records"]),
        "CT_QC_excluded_patients": len(qa["exclusions"]),
        "clinical": clinical,
        "images": {
            "source_all_files": len(osic_files),
            "physical_dicom_files": len(dcms),
            "dicom_files_by_directory": dict(dcm_parts),
            "unique_dicom_sha256": len({r["sha256"] for r in dcms}),
            "manifest_bytes": sum(r["bytes"] for r in osic_files),
            "prior_pixel_decode": {
                "checked": pixel["checked"],
                "decoded": pixel["checked"] - len(pixel["failures"]),
                "failed": len(pixel["failures"]),
                "failure_types": dict(
                    Counter(r["error_type"] for r in pixel["failures"])
                ),
            },
            "CT_QC_exclusion_reasons": dict(
                Counter(r.get("reason", "unknown") for r in qa["exclusions"])
            ),
        },
        "demo_test": {
            "patients": len({r["Patient"] for r in demo}),
            "rows": len(demo),
            "patient_overlap_training": len(
                set(grouped) & {r["Patient"] for r in demo}
            ),
            "independent_validation": False,
        },
        "current_fit": {
            **clinical_description(fibrosis_train),
            **trajectory_description(fibrosis_train),
        },
        "reused_development": {
            **clinical_description(fibrosis_dev),
            **trajectory_description(fibrosis_dev),
        },
        "historical_roles_counts_only": prior_split_counts,
        "historical_original_fit_before_calibration": len(fibrosis_train)
        + prior_split_counts["calibration"]["fibrosis"],
        "historical_original_test_count": len(qa["records"])
        - len(fibrosis_train)
        - len(fibrosis_dev)
        - prior_split_counts["calibration"]["fibrosis"],
        "role": "65 fitting / 29 repeatedly used development; historical partitions do not become fresh validation",
    }
    cohorts.append(osic)

    comet = sources.jsonl(
        "data/processed/geo_fibrosis_clinical/comet_longitudinal_fvc.jsonl"
    )
    geo = sources.json("data/manifests/geo_fibrosis_clinical.json")
    cohorts.append(
        {
            "source": "COMET_IPF",
            "kind": "clinical_only_serial_FVC_already_used",
            "patients": identity_summary(comet)["unique_patient_keys"],
            "records": len(comet),
            "CT_patients": 0,
            "serial_FVC_patients": sum(bool(r.get("targets")) for r in comet),
            "demographics": clinical_description(comet),
            "trajectory": trajectory_description(comet),
            "source_inventory": {
                k: v
                for k, v in geo["COMET_GSE132607"].items()
                if isinstance(v, (int, float, bool))
            },
            "excluded_source_people": len(geo["COMET_GSE132607"]["excluded_patients"]),
            "missing_future_fvc_rows": len(
                geo["COMET_GSE132607"]["missing_future_fvc"]
            ),
            "source_quality_flags": len(geo["COMET_GSE132607"]["quality_flags"]),
            "role": "all 73 used in exploratory expansion; no CT; nominal month timing",
        }
    )
    imperial = sources.jsonl(
        "data/processed/geo_fibrosis_clinical/imperial_baseline_clinical.jsonl"
    )
    cohorts.append(
        {
            "source": "Imperial_GSE93606",
            "kind": "baseline_clinical_auxiliary",
            "patients": identity_summary(imperial)["unique_patient_keys"],
            "records": len(imperial),
            "CT_patients": 0,
            "serial_FVC_patients": 0,
            "diagnoses": categorical_summary(r.get("diagnosis") for r in imperial),
            "age_years": numeric_summary(r.get("age_years") for r in imperial),
            "sex": categorical_summary(r.get("sex") for r in imperial),
            "FVC_percent_predicted": numeric_summary(
                r.get("fvc_percent_predicted") for r in imperial
            ),
            "source_inventory": geo["Imperial_GSE93606"],
            "role": "baseline only; ambiguous progression coding quarantined",
        }
    )

    nhanes = sources.json("data/manifests/nhanes_copd.json")
    audit = sources.jsonl("data/processed/nhanes_copd/cohort_audit.jsonl")
    nhanes_roles = {
        k: sources.count_lines_only(v["path"]) for k, v in nhanes["splits"].items()
    }
    nhanes_used = [r for r in current_train + current_dev if r["task"] == "copd"]
    cohorts.append(
        {
            "source": "NHANES",
            "kind": "clinical_only_obstruction",
            "patients": len(
                {(r["cycle"], r["source_seqn"]) for r in audit if r["eligible"]}
            ),
            "records": len(audit),
            "CT_patients": 0,
            "serial_FVC_patients": 0,
            "cycle_split_patients": nhanes_roles,
            "first_exclusion_reasons": dict(
                Counter(r["first_exclusion_reason"] for r in audit if not r["eligible"])
            ),
            "fit_and_development_only": {
                **clinical_description(nhanes_used, nested=True),
                "label_counts": categorical_summary(
                    r.get("label") for r in nhanes_used
                ),
            },
            "test_labels_and_rows_opened": False,
            "role": "BD-selected age 40–79 A/B-quality subgroup; 253 fit / 233 development / 171 historical temporal count only",
        }
    )

    tcga_all = sources.jsonl("data/processed/tcga_pft_clinical/all_pft_records.jsonl")
    tcga = [r for r in tcga_all if r.get("eligible_post_ratio")]
    cohorts.append(
        {
            "source": "TCGA_PFT",
            "kind": "clinical_oncology_obstruction_auxiliary",
            "patients": identity_summary(tcga_all)["unique_patient_keys"],
            "records": len(tcga_all),
            "CT_patients": None,
            "serial_FVC_patients": 0,
            "post_BD_ratio_eligible": len(tcga),
            "strict_pre_and_post_ratio_eligible": sum(
                r.get("eligible_pre_post_ratio", False) for r in tcga_all
            ),
            "native_CT_candidate_people_all": sum(
                r.get("has_native_ct_candidate", False) for r in tcga_all
            ),
            "eligible_with_native_CT_candidates": sum(
                r.get("has_native_ct_candidate", False) for r in tcga
            ),
            "demographics_all": clinical_description(tcga_all, nested=True),
            "eligible_training": {
                **clinical_description(tcga, nested=True),
                "label_counts": categorical_summary(r.get("label") for r in tcga),
            },
            "role": "179 clinical-only expansion patients; three-person CT pilot is a subset, not extra patients; CT–PFT timing unverified",
        }
    )
    ct_pet = sources.jsonl("data/processed/ct_pet_ventilation/pft_records.jsonl")
    cohorts.append(
        {
            "source": "CT_PET_ventilation",
            "kind": "oncology_function_auxiliary",
            "patients": identity_summary(ct_pet)["unique_patient_keys"],
            "records": len(ct_pet),
            "CT_patients": None,
            "serial_FVC_patients": 0,
            "age_years": numeric_summary(
                r["features"].get("age_years") for r in ct_pet
            ),
            "female_indicator": categorical_summary(
                r["features"].get("female") for r in ct_pet
            ),
            "FEV1_percent_predicted": numeric_summary(
                r.get("fev1_percent_predicted") for r in ct_pet
            ),
            "reported_volume_l_semantics_unverified": numeric_summary(
                r.get("reported_volume_l") for r in ct_pet
            ),
            "role": "three patients with paired inspiration/expiration CT downloaded; no FVC, ratio, BD or adjudicated COPD labels",
        }
    )

    imaging = {}
    for name in [
        "rider_lung_ct",
        "nlst",
        "ct_pet_ventilation_pilot",
        "tcga_pft_ct_pilot",
    ]:
        selection = sources.csv(f"data/manifests/{name}_selection.csv")
        file_rows = None
        if name in ["ct_pet_ventilation_pilot", "tcga_pft_ct_pilot"]:
            file_rows = sources.jsonl(f"data/manifests/{name}_files.jsonl")
        detail = aggregate_imaging(selection, file_rows)
        if name in ["rider_lung_ct", "nlst"]:
            verification = sources.json(f"data/manifests/{name}_verification.json")
            detail["manifest_instances"] = sum(
                r["files"] for r in verification["series_records"]
            )
            detail["manifest_bytes"] = sum(
                r["bytes"] for r in verification["series_records"]
            )
            detail["prior_verification_errors"] = len(verification["errors"])
        imaging[name] = detail
        checks.append(
            {
                "check": f"{name}_selection_instance_count",
                "passed": detail["selected_instances"] == detail["manifest_instances"],
            }
        )
        if name in ["rider_lung_ct", "nlst"]:
            cohorts.append(
                {
                    "source": name.upper(),
                    "kind": "CT_engineering_oncology",
                    "patients": detail["patients"],
                    "records": detail["series"],
                    "CT_patients": detail["patients"],
                    "serial_FVC_patients": 0,
                    "demographics": {
                        k: detail[k] for k in ["age_years", "sex", "demographic_scope"]
                    },
                    "role": "technical acquisition/repeatability or longitudinal ingestion; not fibrosis monitoring validation",
                }
            )

    for source_name, image_name in [
        ("TCGA_PFT", "tcga_pft_ct_pilot"),
        ("CT_PET_ventilation", "ct_pet_ventilation_pilot"),
    ]:
        next(c for c in cohorts if c["source"] == source_name)["CT_patients"] = imaging[
            image_name
        ]["patients"]

    nlst_tables = {}
    nlst_people = None
    nlst_ct_ids = {
        row["PatientID"] for row in sources.csv("data/manifests/nlst_selection.csv")
    }
    nlst_linked = None
    nlst_demographics = None
    clinical_root = root / "data/raw/public/nlst_clinical/nlst_780/extracted"
    for path in sorted(clinical_root.glob("*.csv")):
        rows = sources.csv(str(path.relative_to(root)))
        nlst_tables[path.name] = identity_summary(rows, key="pid")
        if "_prsn_" in path.name:
            nlst_people = nlst_tables[path.name]["unique_patient_keys"]
            nlst_linked = len(nlst_ct_ids & {row["pid"] for row in rows})
            nlst_demographics = {
                "age_years": numeric_summary(
                    float(row["age"]) if row.get("age") else None for row in rows
                ),
                "gender_source_codes": categorical_summary(
                    row.get("gender") for row in rows
                ),
                "smoking_source_codes": categorical_summary(
                    row.get("cigsmok") for row in rows
                ),
            }
    cohorts.append(
        {
            "source": "NLST_public_clinical",
            "kind": "clinical_screening_tables_overlaps_CT_pilot",
            "patients": nlst_people,
            "records": nlst_people,
            "CT_patients": nlst_linked,
            "serial_FVC_patients": 0,
            "tables": nlst_tables,
            "demographics": nlst_demographics,
            "role": "full public clinical subset; the 50 downloaded CT people are included here; no released serial FVC in these tables",
        }
    )

    rate = sources.json("data/manifests/ct_rate_partial.json")
    cohorts.append(
        {
            "source": "CT_RATE_partial",
            "kind": "CT_report_engineering",
            "patients": len({r["patient_id"] for r in rate["records"]}),
            "records": len(rate["records"]),
            "CT_patients": len({r["patient_id"] for r in rate["records"]}),
            "serial_FVC_patients": 0,
            "role": "two corrected-v2 training volumes; full source cohort not acquired",
        }
    )

    
    rad = sources.json("data/manifests/radgenome_text_provenance.json")
    text_files = {}
    text_ids = set()
    for entry in rad["files"]:
        if not entry["filename"].endswith(".csv"):
            continue
        name = "data/raw/public/radgenome_text/" + entry["filename"]
        path = sources.record(name)
        volumes, patients = set(), set()
        rows = 0
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                volume = row["Volumename"]
                patient = "_".join(volume.split("_")[:2])
                rows += 1
                volumes.add(volume)
                patients.add(patient)
        text_ids.update(patients)
        text_files[entry["filename"]] = {
            "rows": rows,
            "source_patient_keys": len(patients),
            "volume_keys": len(volumes),
        }
        checks.append(
            {
                "check": "radgenome_rows_" + Path(entry["filename"]).stem,
                "passed": rows == entry["rows"],
            }
        )
    cohorts.append(
        {
            "source": "RadGenome_text",
            "kind": "weak_report_QA_text",
            "patients": len(text_ids),
            "records": sum(v["rows"] for v in text_files.values()),
            "CT_patients": 0,
            "serial_FVC_patients": 0,
            "files": text_files,
            "patient_key_rule": "first two underscore components of Volumename; source-scoped CT-RATE identity, no global identity guarantee",
            "role": "report/annotation rows only; overlaps CT-RATE provenance, no downloaded images for this text census",
        }
    )
    pilot = {}
    for split in ["train", "validation", "test"]:
        path = f"data/processed/llm_pilot/{split}.jsonl"
        if split == "test":
            pilot[split] = {
                "rows": sources.count_lines_only(path),
                "answers_opened": False,
            }
        else:
            rows = sources.jsonl(path)
            pilot[split] = {
                **identity_summary(rows),
                "answer_counts": categorical_summary(r.get("answer") for r in rows),
            }
    cohorts.append(
        {
            "source": "RadGenome_LLM_pilot",
            "kind": "derived_subset_not_extra_people",
            "patients": sum(v["rows"] for v in pilot.values()),
            "records": sum(v["rows"] for v in pilot.values()),
            "CT_patients": 0,
            "serial_FVC_patients": 0,
            "splits": pilot,
            "role": "2,256 source-derived text examples; test answers not opened; not additional independent clinical participants",
        }
    )

    expanded = sources.jsonl("data/processed/shared_lung_expanded_tcga/train.jsonl")

    def source_key(row):
        if row["task"] == "fibrosis":
            return "COMET" if row.get("cohort") == "COMET_IPF_US" else "OSIC"
        return "NHANES" if row.get("source") == "CDC_NHANES" else "TCGA"

    composition = dict(Counter(source_key(r) for r in expanded))
    checks.append(
        {
            "check": "expanded_patient_rows_unique",
            "passed": identity_summary(expanded)["repeated_identity_rows"] == 0,
        }
    )
    checks.append(
        {
            "check": "expanded_composition_matches_current_sources",
            "passed": composition
            == {
                "OSIC": len(fibrosis_train),
                "COMET": len(comet),
                "NHANES": nhanes_roles["train"],
                "TCGA": len(tcga),
            },
        }
    )
    registry = sources.csv("metadata/dataset_registry.csv")
    legacy_osic = next(r for r in registry if r["dataset"] == "osic_fibrosis")
    checks.append(
        {
            "check": "OSIC_registry_physical_dicom_count",
            "passed": int(legacy_osic["dicom_files"]) == len(dcms),
        }
    )
    roots = sorted(p for p in (root / "data/raw/public").iterdir() if p.is_dir())
    with ThreadPoolExecutor(max_workers=min(16, len(roots))) as pool:
        disk = {
            str(path.relative_to(root)): result
            for path, result in zip(roots, pool.map(disk_inventory, roots))
        }
    checks.append(
        {
            "check": "OSIC_current_tree_file_count",
            "passed": disk["data/raw/public/osic_fibrosis"]["files"] == len(osic_files),
        }
    )
    checks.append(
        {
            "check": "OSIC_current_tree_byte_count",
            "passed": disk["data/raw/public/osic_fibrosis"]["bytes"]
            == sum(r["bytes"] for r in osic_files),
        }
    )
    return {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "scope": "current local source census; no model predictions or evaluation metrics computed",
        "global_unique_patient_total": None,
        "global_total_reason": "source identities and derived/overlapping subsets cannot be summed into a globally deduplicated clinical cohort",
        "new_user_cohort": {
            "path_linked": False,
            "inventoried": False,
            "outcomes_opened": False,
        },
        "cohorts": cohorts,
        "imaging_details": imaging,
        "raw_directory_inventory": disk,
        "expanded_training": {
            "records": len(expanded),
            "composition": composition,
            "task_counts": dict(Counter(r["task"] for r in expanded)),
            "distinct_source_keys": identity_summary(expanded)["unique_patient_keys"],
            "scope": "fitting-record count; not a paired CT–FVC patient count",
        },
        "not_downloaded": [
            {"source": r["dataset"], "status": r["status"]}
            for r in registry
            if "not_downloaded" in r["status"]
        ],
        "historical_holdout_rows_opened": False,
        "historical_holdout_handling": "counts, roles and file hashes only; no heldout targets, labels, predictions or performance summaries extracted",
        "checks": checks,
        "all_checks_passed": all(c["passed"] for c in checks),
        "source_receipts": dict(sorted(sources.receipts.items())),
        "verification_limit": "runtime file/byte census and metadata hashes; prior pixel/hash receipts are reported, not a fresh full pixel decode or raw-image rehash",
    }


def render_markdown(report):
    lines = [
        "# Local data and cohort statistics",
        "",
        f"Generated {report['created_utc']} by `scripts/summarize_cohorts.py`.",
        "",
        "We have substantial CT and text data, but the current paired CT–serial-FVC development cohort remains OSIC. Files, visits, tasks and source-derived subsets are not independent patients. No globally deduplicated patient total is claimed.",
        "",
        "| Source | Source people/keys | Records in stated scope | People with local CT | Serial-FVC people | Role |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for cohort in report["cohorts"]:
        lines.append(
            f"| {cohort['source']} | {cohort['patients']} | {cohort['records']} | {cohort['CT_patients']} | {cohort['serial_FVC_patients']} | {cohort['role']} |"
        )
    osic = next(c for c in report["cohorts"] if c["source"] == "OSIC")
    image = osic["images"]
    lines += [
        "",
        "## OSIC roles and denominator reconciliation",
        "",
        f"The original clinical release contains {osic['patients']} people and {osic['records']} FVC rows. Conservative CT QA retained {osic['qualified_CT_patients']} people and excluded {osic['CT_QC_excluded_patients']} from that image pipeline; original files remain present.",
        "",
        f"The downloaded package has {image['source_all_files']:,} files, including {image['physical_dicom_files']:,} DICOM files: {image['dicom_files_by_directory']['train']:,} train and {image['dicom_files_by_directory']['test']:,} demonstration-test copies. There are {image['unique_dicom_sha256']:,} distinct DICOM SHA-256 values. Thus the old registry's 34,287 is a physical-file denominator, not independent slices or patients. The five demonstration patients overlap training.",
        "",
        "| Current/historical role | People | Future targets used in current records | Interpretation |",
        "| --- | ---: | ---: | --- |",
        f"| Current OSIC fitting | {osic['current_fit']['patients']} | {osic['current_fit']['observed_future_fvc_targets']} | Development fitting |",
        f"| Reused OSIC development | {osic['reused_development']['patients']} | {osic['reused_development']['observed_future_fvc_targets']} | Repeated selection; no independent-test claim |",
        f"| Historical calibration | {osic['historical_roles_counts_only']['calibration']['fibrosis']} | Withheld | Previous role; file counted and hashed only |",
        f"| Original OSIC test | {osic['historical_original_test_count']} | Withheld | Historically used; cannot relabel as fresh |",
        f"| Imaging-QA exclusions | {osic['CT_QC_excluded_patients']} | Withheld | Clinical-only same-source stress group |",
        "",
        f"The original image-qualified fitting partition had {osic['historical_original_fit_before_calibration']} people before the calibration carve-out. The two-update monitoring subset has {osic['current_fit']['targets_after_two_observations']} fitting and {osic['reused_development']['targets_after_two_observations']} development future targets after two earlier observations; these remain correlated observations from the same people.",
        "",
        "## Demographics and missingness",
        "",
        "Numeric summaries use finite observed values; missing values have their own denominators. Quantiles use linear interpolation. Sex/smoking values retain source categories; ever-smoking is not converted to current/former smoking. DICOM ages and sex are descriptive deidentified fields, not adjudicated clinical demographics.",
        "",
        "| Analysis group | n with age / missing | Age median (IQR), years | Baseline FVC median (IQR), mL |",
        "| --- | ---: | --- | --- |",
    ]
    descriptions = [
        ("OSIC fit", osic["current_fit"]),
        ("OSIC reused development", osic["reused_development"]),
    ]
    comet = next(c for c in report["cohorts"] if c["source"] == "COMET_IPF")
    descriptions.append(("COMET already-used clinical cohort", comet["demographics"]))
    for label, desc in descriptions:
        age, fvc = desc["age_years"], desc["baseline_fvc_ml"]
        fmt = lambda value: "Unknown" if value is None else f"{value:.1f}"
        lines.append(
            f"| {label} | {age['n']} / {age['missing']} | {fmt(age['median'])} ({fmt(age['q1'])}–{fmt(age['q3'])}) | {fmt(fvc['median'])} ({fmt(fvc['q1'])}–{fmt(fvc['q3'])}) |"
        )
    lines += [
        "",
        "The JSON contains source-specific age/sex/smoking distributions, missing predictor counts, visit counts/timing, observed outcome summaries for the used fitting/development sources, and technical imaging acquisition summaries. Historical holdout files were counted and hashed without loading their rows. NHANES demographic/label summaries cover the 486 fitting/development records only; the 171-record historical temporal group remains counts-only.",
        "",
        "## Expanded model denominator",
        "",
        f"The expanded fitting file has {report['expanded_training']['records']} records: "
        + ", ".join(
            f"{n} {name}"
            for name, n in report["expanded_training"]["composition"].items()
        )
        + ". "
        f"These comprise {report['expanded_training']['task_counts']['fibrosis']} fibrosis records and {report['expanded_training']['task_counts']['copd']} obstruction records. Only the {report['expanded_training']['composition']['OSIC']} OSIC fibrosis fitting patients have the paired imaging used by that expansion; COMET has no CT, NHANES has no CT, and the TCGA image pilot is not used in the clinical expansion.",
        "",
        "TCGA and CT-PET are lung-cancer auxiliary resources. Reported obstruction or FEV1 values do not establish early-COPD diagnosis or longitudinal fibrosis validation. RIDER/NLST are engineering cohorts. RadGenome report/VQA rows and its 2,256-example LLM subset overlap source provenance and are not additional independent clinical patients.",
        "",
        "## Raw files and reproducibility",
        "",
        "| Local raw directory | Files currently present | Bytes currently present |",
        "| --- | ---: | ---: |",
    ]
    for name, row in report["raw_directory_inventory"].items():
        lines.append(f"| `{name}` | {row['files']:,} | {row['bytes']:,} |")
    lines += [
        "",
        "These byte counts include source metadata within each directory. They are disk counts, not independent clinical information. Prior image-integrity and pixel-decode receipts remain authoritative for their recorded checks; this census does not repeat a full raw-image rehash or pixel decode.",
        "",
        "Rebuild with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/summarize_cohorts.py`. Outputs: [JSON](../metadata/cohort_statistics.json), [CSV](../metadata/cohort_statistics.csv). Each input metadata/clinical table has a runtime SHA-256 receipt in the JSON; no patient rows, identifiers or predictions are written to these reports.",
        "",
        f"Runtime consistency checks: {sum(c['passed'] for c in report['checks'])}/{len(report['checks'])} passed. The user's separately reported cohort is not yet linked or counted. Access alternatives are described in [external cohort feasibility](EXTERNAL_COHORT_FEASIBILITY.md).",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    root = args.root.resolve()
    report = build_report(root)
    (root / "metadata/cohort_statistics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    columns = [
        "source",
        "kind",
        "patients",
        "records",
        "CT_patients",
        "serial_FVC_patients",
        "role",
    ]
    with (root / "metadata/cohort_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["cohorts"])
    (root / "docs/DATA_AND_COHORT_STATISTICS.md").write_text(render_markdown(report))
    print(
        json.dumps(
            {
                "cohorts": len(report["cohorts"]),
                "all_checks_passed": report["all_checks_passed"],
                "outputs": [
                    "metadata/cohort_statistics.json",
                    "metadata/cohort_statistics.csv",
                    "docs/DATA_AND_COHORT_STATISTICS.md",
                ],
            }
        )
    )
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
