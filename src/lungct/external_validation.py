'Outcome-separated intake and paired analysis for a frozen FVC study.'

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def exact_keys(row, required, optional=()):
    if not isinstance(row, dict) or not set(required) <= row.keys():
        raise ValueError("Missing required structured fields")
    if row.keys() - set(required) - set(optional):
        raise ValueError("Unexpected field: keep outcomes and free text separate")


def number(value, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Use a numeric value in the stated unit")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError("Nonfinite or nonpositive measurement")
    return result


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("Use a nonidentifying alphanumeric identifier")
    if value in {".", ".."}:
        raise ValueError("Invalid identifier")
    return value


def read_snapshots(path, protocol, forbidden_ids=()):
    'Validate pre-landmark snapshots; never open a future-outcome file.'
    rows, seen, volumes = [], set(), set()
    forbidden_ids = set(forbidden_ids)
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        exact_keys(
            row,
            [
                "patient_id",
                "cohort_id",
                "site_id",
                "diagnosis",
                "diagnosis_available_day",
                "alive_with_native_lungs_at_assessment",
                "baseline",
                "ct",
                "history",
                "assessment_day",
                "feature_manifest",
            ],
        )
        patient = identifier(row["patient_id"])
        identifier(row["cohort_id"])
        identifier(row["site_id"])
        if patient in seen or patient in forbidden_ids:
            raise ValueError("Duplicate or previously exposed patient identifier")
        seen.add(patient)
        baseline, ct = row["baseline"], row["ct"]
        exact_keys(
            baseline,
            [
                "pft_day",
                "available_day",
                "fvc_ml",
                "fvc_percent_predicted",
                "age_years",
                "sex",
                "smoking_status",
            ],
        )
        exact_keys(
            ct,
            [
                "acquisition_day",
                "available_day",
                "quality_accepted",
                "source_volume_sha256",
            ],
        )
        pft_day = number(baseline["pft_day"])
        base_available = number(baseline["available_day"])
        ct_day = number(ct["acquisition_day"])
        ct_available = number(ct["available_day"])
        assessment = number(row["assessment_day"])
        if (
            row["diagnosis"] != "IPF"
            or number(row["diagnosis_available_day"]) > assessment
        ):
            raise ValueError(
                "Primary cohort requires confirmed IPF known by assessment"
            )
        if row["alive_with_native_lungs_at_assessment"] is not True:
            raise ValueError("Primary landmark requires alive/native-lung status")
        if ct_day != 0 or base_available < pft_day or ct_available < ct_day:
            raise ValueError("Use CT day zero and valid measurement availability dates")
        if abs(pft_day - ct_day) > protocol["baseline_ct_pft_maximum_gap_days"]:
            raise ValueError("Baseline CT/PFT gap exceeds the draft protocol")
        if ct["quality_accepted"] is not True or not re.fullmatch(
            r"[a-f0-9]{64}", ct["source_volume_sha256"]
        ):
            raise ValueError("Need accepted CT quality and source-volume SHA-256")
        if ct["source_volume_sha256"] in volumes:
            raise ValueError("Identical CT source reused across patient identifiers")
        volumes.add(ct["source_volume_sha256"])
        initial = max(base_available, ct_available)
        for name in ["fvc_ml", "fvc_percent_predicted", "age_years"]:
            number(baseline[name], positive=True)
        if baseline["age_years"] < 18:
            raise ValueError("Primary cohort is restricted to adults")
        if baseline["sex"] not in {"Male", "Female"} or baseline[
            "smoking_status"
        ] not in {"Ex-smoker", "Currently smokes", "Never smoked"}:
            raise ValueError(
                "Unsupported model category; record exclusion, do not invent values"
            )
        history = row["history"]
        if not isinstance(history, list) or len(history) != protocol["history_count"]:
            raise ValueError(
                "Primary snapshot requires exactly two available follow-up PFTs"
            )
        days, availability = [], []
        for visit in history:
            exact_keys(visit, ["day", "available_day", "fvc_ml"])
            day, available = number(visit["day"]), number(visit["available_day"])
            number(visit["fvc_ml"], positive=True)
            if day <= initial or available < day or available > assessment:
                raise ValueError(
                    "History must follow original assessment and be available by the landmark"
                )
            days.append(day)
            availability.append(available)
        if (
            len(set(days)) != len(days)
            or assessment != max(availability)
            or assessment < initial
        ):
            raise ValueError(
                "Use distinct PFT dates and the second-PFT availability landmark"
            )
        target = assessment + protocol["forecast_days"]
        if target > initial + protocol["maximum_days_after_initial_assessment"]:
            raise ValueError(
                "Primary forecast exceeds the original 52-week support horizon"
            )
        if not isinstance(row["feature_manifest"], str) or not row["feature_manifest"]:
            raise ValueError("Need a patient-bound baseline feature manifest")
        rows.append(row)
    if not rows:
        raise ValueError("No valid assessment snapshots")
    if len({r["cohort_id"] for r in rows}) != 1:
        raise ValueError("Audit independent cohorts separately")
    return rows


def baseline_record(snapshot):
    """Map relative-day intake to the unchanged model's original week clock."""
    b, ct = snapshot["baseline"], snapshot["ct"]
    return {
        "patient_id": snapshot["patient_id"],
        "task": "fibrosis",
        "baseline_fvc_ml": b["fvc_ml"],
        "baseline_percent": b["fvc_percent_predicted"],
        "baseline_age": b["age_years"],
        "baseline_sex": b["sex"],
        "baseline_smoking_status": b["smoking_status"],
        "baseline_week": b["pft_day"] / 7,
        "landmark_week": max(b["available_day"], ct["available_day"]) / 7,
        "features_path": None,
    }


def snapshot_summary(rows):
    return {
        "patients": len(rows),
        "sites": dict(sorted(Counter(r["site_id"] for r in rows).items())),
        "cohort_id": rows[0]["cohort_id"],
        "available_followup_pfts": sum(len(r["history"]) for r in rows),
        "future_fvc_values_read": 0,
        "identity_check_limit": "Local identifiers detect exact matches only; custodian crosswalk is required for independently recoded identities",
    }


def make_artifact_lock(root, paths, protocol_path):
    root = Path(root).resolve()
    records = []
    for path in sorted({Path(p).resolve() for p in [*paths, protocol_path]}):
        records.append(
            {
                "path": str(path.relative_to(root)),
                "sha256": file_sha(path),
                "bytes": path.stat().st_size,
            }
        )
    return {
        "format_version": 1,
        "protocol_path": str(Path(protocol_path).resolve().relative_to(root)),
        "files": records,
        "scope": "Research candidate and analysis identity; not a registered or clinically approved protocol",
    }


def verify_artifact_lock(root, lock):
    if lock.get("format_version") != 1 or not lock.get("files"):
        raise ValueError("Invalid artifact lock")
    root = Path(root).resolve()
    if lock.get("protocol_path") not in {item["path"] for item in lock["files"]}:
        raise ValueError("Protocol identity is not locked")
    for item in lock["files"]:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root) or file_sha(path) != item["sha256"]:
            raise ValueError("Locked model, protocol or implementation changed")


def select_outcome(row, target_day, window_days):
    """One nearest FVC, tie earlier; death/transplant are distinct missing states."""
    exact_keys(
        row,
        [
            "patient_id",
            "measurements",
            "death_day",
            "transplant_day",
            "last_contact_day",
            "missing_reason",
            "vital_status_at_target",
            "lung_status_at_target",
        ],
    )
    identifier(row["patient_id"])
    if row["missing_reason"] is not None and not isinstance(row["missing_reason"], str):
        raise ValueError("Missingness reason must be a string or null")
    for field in ["death_day", "transplant_day", "last_contact_day"]:
        if row[field] is not None:
            number(row[field])
    if row["vital_status_at_target"] not in {"alive", "dead", "unknown"} or row[
        "lung_status_at_target"
    ] not in {"native", "transplanted", "unknown"}:
        raise ValueError(
            "Explicit target vital/lung status is required, including unknown"
        )
    if (
        row["death_day"] is not None
        and row["death_day"] <= target_day
        and row["vital_status_at_target"] != "dead"
    ):
        raise ValueError("Death date and target vital status disagree")
    if (
        row["transplant_day"] is not None
        and row["transplant_day"] <= target_day
        and row["lung_status_at_target"] != "transplanted"
    ):
        raise ValueError("Transplant date and target lung status disagree")
    if (
        row["death_day"] is not None
        and row["death_day"] > target_day
        and row["vital_status_at_target"] == "dead"
    ):
        raise ValueError("Death after target contradicts reported death before target")
    if (
        row["transplant_day"] is not None
        and row["transplant_day"] > target_day
        and row["lung_status_at_target"] == "transplanted"
    ):
        raise ValueError("Transplant after target contradicts reported target status")
    visits, seen = [], set()
    if not isinstance(row["measurements"], list):
        raise TypeError("Outcome measurements must be a list")
    for visit in row["measurements"]:
        exact_keys(visit, ["day", "fvc_ml"])
        day = number(visit["day"])
        value = number(visit["fvc_ml"], positive=True)
        if day in seen:
            raise ValueError(
                "Collapse same-day replicate spirometry by a prespecified rule"
            )
        seen.add(day)
        if any(
            row[k] is not None and day > row[k]
            for k in ["death_day", "last_contact_day"]
        ):
            raise ValueError("Outcome measurement follows death or last contact")
        if abs(day - target_day) <= window_days and (
            row["transplant_day"] is None or day < row["transplant_day"]
        ):
            visits.append((day, value))
    if row["vital_status_at_target"] == "dead":
        return None, "death_before_nominal_target"
    if row["lung_status_at_target"] == "transplanted":
        return None, "transplant_before_nominal_target"
    if (
        row["vital_status_at_target"] == "unknown"
        or row["lung_status_at_target"] == "unknown"
    ):
        return None, "unknown_vital_or_transplant_status_at_target"
    if not visits:
        return None, "no_fvc_in_target_window"
    selected = min(visits, key=lambda v: (abs(v[0] - target_day), v[0]))
    return {"day": selected[0], "fvc_ml": selected[1]}, "observed"


def paired_metrics(predictions, outcomes, protocol):
    'Evaluate identical patient panels; sites fixed, patients resampled within site.'
    prediction_ids = [r["patient_id"] for r in predictions]
    outcome_ids = [r["patient_id"] for r in outcomes]
    if len(set(prediction_ids)) != len(prediction_ids) or len(set(outcome_ids)) != len(
        outcome_ids
    ):
        raise ValueError("Duplicate patient rows")
    if set(prediction_ids) != set(outcome_ids):
        raise ValueError(
            "Every forecast needs an outcome/status row; do not silently drop patients"
        )
    indexed = {r["patient_id"]: r for r in outcomes}
    evaluable, flow, lags = [], Counter(), []
    arms = [*protocol["arms"], "latest_fvc"]
    for forecast in predictions:
        if set(forecast["predictions_ml"]) != set(arms):
            raise ValueError("Missing or unexpected comparison arm")
        values = [number(forecast["predictions_ml"][arm]) for arm in arms]
        outcome = indexed[forecast["patient_id"]]
        assessment = number(forecast["assessment_day"])
        target = number(forecast["target_day"])
        if target != assessment + protocol["forecast_days"]:
            raise ValueError(
                "Forecast target does not match the locked nominal horizon"
            )
        for field in ["death_day", "transplant_day"]:
            if outcome.get(field) is not None and number(outcome[field]) <= assessment:
                raise ValueError("Terminal event precedes the forecast landmark")
        if (
            outcome.get("last_contact_day") is not None
            and number(outcome["last_contact_day"]) < assessment
        ):
            raise ValueError("Last contact precedes the forecast landmark")
        selected, status = select_outcome(
            outcome, target, protocol["outcome_window_days"]
        )
        flow[status] += 1
        if selected is not None:
            evaluable.append((forecast["site_id"], selected["fvc_ml"], values))
            lags.append(selected["day"] - forecast["target_day"])
    result = {
        "forecast_patients": len(predictions),
        "outcome_flow": dict(flow),
        "evaluable_patients": len(evaluable),
        "estimand": "Observed in-window FVC among forecast patients alive with native lungs at nominal target; missingness may be informative",
        "external_clinical_validation_established": False,
    }
    if not evaluable:
        return result
    actual = np.asarray([r[1] for r in evaluable])
    estimated = np.asarray([r[2] for r in evaluable])
    errors = np.abs(estimated - actual[:, None])
    primary, reference = protocol["primary_arm"], protocol["reference_arm"]
    delta = errors[:, arms.index(primary)] - errors[:, arms.index(reference)]
    sites = np.asarray([r[0] for r in evaluable])
    groups = [np.flatnonzero(sites == site) for site in sorted(set(sites))]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    samples = []
    singleton_sites = sum(len(g) == 1 for g in groups)
    if len(delta) >= 2 and singleton_sites == 0:
        for _ in range(protocol["bootstrap_repetitions"]):
            indices = np.concatenate(
                [rng.choice(g, len(g), replace=True) for g in groups]
            )
            samples.append(float(delta[indices].mean()))
    result.update(
        {
            "metrics_by_arm": {
                arm: {
                    "mae_ml": float(errors[:, i].mean()),
                    "rmse_ml": float(np.sqrt(np.mean((estimated[:, i] - actual) ** 2))),
                    "mean_prediction_minus_observed_ml": float(
                        np.mean(estimated[:, i] - actual)
                    ),
                }
                for i, arm in enumerate(arms)
            },
            "primary_paired_delta_mae_ml": float(delta.mean()),
            "primary_95_percentile_ci_ml": np.quantile(samples, [0.025, 0.975]).tolist()
            if samples
            else None,
            "bootstrap": "Patients within fixed sites; no inference about new sites; small samples may give unstable intervals",
            "bootstrap_information": {
                "singleton_sites": singleton_sites,
                "all_sites_singleton": singleton_sites == len(groups),
                "interval_suppressed_for_unidentified_site_variance": singleton_sites
                > 0,
            },
            "target_measurement_lag_days": {
                "minimum": min(lags),
                "median": float(np.median(lags)),
                "maximum": max(lags),
            },
            "by_site": {
                str(site): {
                    "patients": int(sum(sites == site)),
                    "paired_delta_mae_ml": float(delta[sites == site].mean()),
                }
                for site in sorted(set(sites))
            },
            "equivalence_established": False,
            "interpretation": "A confidence interval crossing zero does not establish equivalence or clinical utility",
        }
    )
    return result
