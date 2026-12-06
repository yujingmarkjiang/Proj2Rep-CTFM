"""Whole-cohort accounting around the unchanged, frozen v1 FVC models."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from lungct.external_validation import exact_keys, identifier, number, select_outcome


def read_source_flow(path):
    'Read only pre-outcome eligibility and input availability attestations.'
    rows, seen = [], set()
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
                "landmark_eligible",
                "assessment_day",
                "exclusion_reason",
                "snapshot_unavailable_reason",
            ],
        )
        for field in ["patient_id", "cohort_id", "site_id"]:
            identifier(row[field])
        if row["patient_id"] in seen:
            raise ValueError("Duplicate patient in source flow")
        seen.add(row["patient_id"])
        if type(row["landmark_eligible"]) is not bool:
            raise TypeError("Eligibility must be explicitly true or false")
        if row["landmark_eligible"]:
            number(row["assessment_day"])
            if row["exclusion_reason"] is not None:
                raise ValueError("Eligible person cannot have an eligibility exclusion")
        else:
            if (
                not isinstance(row["exclusion_reason"], str)
                or not row["exclusion_reason"].strip()
            ):
                raise ValueError("Every excluded person needs a pre-outcome reason")
            if row["assessment_day"] is not None:
                number(row["assessment_day"])
        reason = row["snapshot_unavailable_reason"]
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Use null or a nonempty snapshot-unavailability reason")
        rows.append(row)
    if not rows or len({r["cohort_id"] for r in rows}) != 1:
        raise ValueError("Provide one nonempty source cohort")
    return rows


def validate_snapshot_flow(flow, snapshots):
    """Require every eligible person to have a snapshot or an explicit reason."""
    eligible = {r["patient_id"]: r for r in flow if r["landmark_eligible"]}
    seen = set()
    for snapshot in snapshots:
        patient = snapshot["patient_id"]
        if patient not in eligible or patient in seen:
            raise ValueError(
                "Snapshot patient is duplicate or outside the eligible source flow"
            )
        seen.add(patient)
        row = eligible[patient]
        for field in ["site_id", "cohort_id", "assessment_day"]:
            if snapshot[field] != row[field]:
                raise ValueError("Snapshot and source-flow metadata disagree")
        if row["snapshot_unavailable_reason"] is not None:
            raise ValueError(
                "Available snapshot contradicts an unavailable-snapshot reason"
            )
    for patient, row in eligible.items():
        if patient not in seen and row["snapshot_unavailable_reason"] is None:
            raise ValueError(
                "Eligible person was silently omitted from snapshot accounting"
            )
    return eligible


def prediction_flow(flow, predictions, protocol):
    """Return coverage with all eligible patients retained in denominators."""
    eligible = {r["patient_id"]: r for r in flow if r["landmark_eligible"]}
    by_id = {}
    arms = [*protocol["arms"], "latest_fvc"]
    for prediction in predictions:
        patient = prediction["patient_id"]
        if patient not in eligible or patient in by_id:
            raise ValueError("Prediction outside eligible flow or duplicated")
        row = eligible[patient]
        if (
            prediction["site_id"] != row["site_id"]
            or prediction["assessment_day"] != row["assessment_day"]
        ):
            raise ValueError("Prediction assessment/site differs from eligible flow")
        if (
            prediction["target_day"]
            != row["assessment_day"] + protocol["forecast_days"]
        ):
            raise ValueError("Prediction moved from nominal target")
        if set(prediction["predictions_ml"]) != set(arms) or set(
            prediction["arm_status"]
        ) != set(arms):
            raise ValueError("Prediction arms differ from the frozen protocol")
        for arm in arms:
            value, status = (
                prediction["predictions_ml"][arm],
                prediction["arm_status"][arm],
            )
            if value is None:
                if not isinstance(status, str) or not status or status == "predicted":
                    raise ValueError(
                        "Unavailable forecast needs a failure/availability code"
                    )
            else:
                number(value)
                if status != "predicted":
                    raise ValueError("Available forecast has a contradictory status")
        by_id[patient] = prediction
    for patient, row in eligible.items():
        if patient not in by_id and row["snapshot_unavailable_reason"] is None:
            raise ValueError(
                "Eligible patient has neither predictions nor an input-failure reason"
            )
    primary, reference = protocol["primary_arm"], protocol["reference_arm"]
    n = len(eligible)
    coverage = {}
    for arm in arms:
        success = sum(r["predictions_ml"][arm] is not None for r in predictions)
        reasons = Counter(
            r["arm_status"][arm]
            for r in predictions
            if r["predictions_ml"][arm] is None
        )
        for patient, row in eligible.items():
            if patient not in by_id:
                reasons[
                    "snapshot_unavailable:" + row["snapshot_unavailable_reason"]
                ] += 1
        coverage[arm] = {
            "successful_patients": success,
            "eligible_patients": n,
            "coverage_fraction": success / n if n else None,
            "unavailable_by_reason": dict(sorted(reasons.items())),
        }
    common = sum(
        r["predictions_ml"][primary] is not None
        and r["predictions_ml"][reference] is not None
        for r in predictions
    )
    return {
        "source_people": len(flow),
        "landmark_eligible_people": n,
        "excluded_people": len(flow) - n,
        "eligibility_exclusions": dict(
            sorted(
                Counter(
                    r["exclusion_reason"] for r in flow if not r["landmark_eligible"]
                ).items()
            )
        ),
        "eligible_with_snapshots": len(predictions),
        "eligible_without_snapshots": n - len(predictions),
        "common_primary_forecasts": common,
        "common_primary_coverage_fraction": common / n if n else None,
        "by_arm": coverage,
        "eligibility_source": "Pre-outcome custodian attestation; this report does not independently adjudicate clinical eligibility",
    }


def prediction_contrast_diagnostic(predictions, protocol):
    """A deterministic pre-outcome bound for this exact paired forecast panel."""
    primary, reference = protocol["primary_arm"], protocol["reference_arm"]
    separations = [
        abs(
            number(row["predictions_ml"][primary])
            - number(row["predictions_ml"][reference])
        )
        for row in predictions
        if row["predictions_ml"][primary] is not None
        and row["predictions_ml"][reference] is not None
    ]
    return {
        "paired_forecast_patients": len(separations),
        "mean_prediction_separation_ceiling_ml": float(np.mean(separations))
        if separations
        else None,
        "maximum_patient_prediction_separation_ml": max(separations)
        if separations
        else None,
        "identical_prediction_patients": sum(value == 0 for value in separations),
        "future_outcome_values_read": 0,
        "scope": "Algebraic ceiling on absolute mean paired MAE difference for this exact forecast panel and any finite mathematical outcomes; does not define FVC after a terminal event or bound a differently selected observed-outcome subset",
    }


def full_outcome_flow(flow, outcomes, protocol):
    """Count outcome availability even for patients whose models could not run."""
    eligible = {r["patient_id"]: r for r in flow if r["landmark_eligible"]}
    by_id = {r["patient_id"]: r for r in outcomes}
    if len(by_id) != len(outcomes) or set(by_id) != set(eligible):
        raise ValueError(
            "Every eligible person needs exactly one outcome/status row, including model failures"
        )
    counts, by_site = Counter(), {}
    for patient, row in eligible.items():
        outcome = by_id[patient]
        assessment = number(row["assessment_day"])
        for field in ["death_day", "transplant_day"]:
            if outcome.get(field) is not None and number(outcome[field]) <= assessment:
                raise ValueError("A terminal event precedes the eligibility landmark")
        if (
            outcome.get("last_contact_day") is not None
            and number(outcome["last_contact_day"]) < assessment
        ):
            raise ValueError("Last contact precedes the eligibility landmark")
        _, status = select_outcome(
            outcome,
            assessment + protocol["forecast_days"],
            protocol["outcome_window_days"],
        )
        counts[status] += 1
        by_site.setdefault(row["site_id"], Counter())[status] += 1
    return {
        "eligible_people": len(eligible),
        "outcome_status_counts": dict(counts),
        "by_site": {site: dict(counts) for site, counts in sorted(by_site.items())},
    }


def paired_panel(predictions, outcomes, protocol, primary=None, reference=None):
    """Construct one explicit paired comparison, never a changing arm panel."""
    primary = primary or protocol["primary_arm"]
    reference = reference or protocol["reference_arm"]
    subset = [
        r
        for r in predictions
        if r["predictions_ml"][primary] is not None
        and r["predictions_ml"][reference] is not None
    ]
    by_id = {r["patient_id"]: r for r in outcomes}
    if len(by_id) != len(outcomes):
        raise ValueError("Duplicate outcome patient")
    names = list(dict.fromkeys([primary, reference, "latest_fvc"]))
    forecasts, selected_outcomes = [], []
    for row in subset:
        if row["patient_id"] not in by_id:
            raise ValueError("Paired forecast has no outcome/status row")
        view = {
            k: row[k] for k in ["patient_id", "site_id", "assessment_day", "target_day"]
        }
        view["predictions_ml"] = {name: row["predictions_ml"][name] for name in names}
        forecasts.append(view)
        selected_outcomes.append(by_id[row["patient_id"]])
    subconfig = {
        **protocol,
        "arms": {
            name: protocol["arms"].get(name, "latest_observation")
            for name in names
            if name != "latest_fvc"
        },
        "primary_arm": primary,
        "reference_arm": reference,
    }
    return forecasts, selected_outcomes, subconfig


def observed_arrays(predictions, outcomes, protocol, arm):
    """One selected outcome per person, on an explicitly supplied panel."""
    by_id = {r["patient_id"]: r for r in outcomes}
    actual, estimated, sites, patients = [], [], [], []
    for row in predictions:
        selected, _ = select_outcome(
            by_id[row["patient_id"]], row["target_day"], protocol["outcome_window_days"]
        )
        if selected is not None and row["predictions_ml"][arm] is not None:
            actual.append(selected["fvc_ml"])
            estimated.append(row["predictions_ml"][arm])
            sites.append(row["site_id"])
            patients.append(row["patient_id"])
    return np.asarray(actual), np.asarray(estimated), sites, patients
