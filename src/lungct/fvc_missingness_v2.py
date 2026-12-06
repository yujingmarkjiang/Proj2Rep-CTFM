'Algebraic sensitivity to missing paired FVC outcomes, without FVC imputation.'

from __future__ import annotations

import math
from collections import Counter

from lungct.external_validation import identifier, number, select_outcome

SIGNED_FRACTION_GRID = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)


def paired_error_difference_bounds(prediction_a, prediction_b):
    """Return universal bounds, without imposing positive/physiological y support."""
    separation = abs(number(prediction_a) - number(prediction_b))
    if not math.isfinite(separation):
        raise ValueError("Prediction separation overflowed finite mL arithmetic")
    return -separation, separation


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _fraction_grid(values):
    result = tuple(number(value) for value in values)
    if (
        not result
        or result != tuple(sorted(set(result)))
        or result[0] != -1
        or result[-1] != 1
        or 0 not in result
    ):
        raise ValueError(
            "Prespecified grid must be ordered, unique, within [-1,1], including -1,0,1"
        )
    return result


def paired_missingness_sensitivity(
    predictions, outcomes, protocol, fraction_grid=SIGNED_FRACTION_GRID
):
    'Bound the finite-panel mean difference among confirmed alive/native patients.'
    fractions = _fraction_grid(fraction_grid)
    primary, reference = protocol["primary_arm"], protocol["reference_arm"]
    arms = set(protocol["arms"]) | {"latest_fvc"}
    if primary == reference or primary not in arms or reference not in arms:
        raise ValueError("Need two distinct named comparison arms")
    horizon, window = (
        number(protocol["forecast_days"], positive=True),
        number(protocol["outcome_window_days"]),
    )
    if not 0 <= window < horizon:
        raise ValueError("Outcome window must remain strictly after the landmark")
    prediction_ids = [identifier(r["patient_id"]) for r in predictions]
    outcome_ids = [identifier(r["patient_id"]) for r in outcomes]
    if len(set(prediction_ids)) != len(prediction_ids) or len(set(outcome_ids)) != len(
        outcome_ids
    ):
        raise ValueError("Duplicate patient rows")
    if set(prediction_ids) != set(outcome_ids):
        raise ValueError("Every forecast needs exactly one outcome/status row")
    indexed = {r["patient_id"]: r for r in outcomes}
    observed_delta, observed_separations = [], []
    all_separations, alive_native_separations, missing_separations = [], [], []
    flow, missing_reasons = Counter(), Counter()
    for forecast in predictions:
        if set(forecast["predictions_ml"]) != arms:
            raise ValueError("Missing or unexpected comparison arm")
        values = {
            key: number(value) for key, value in forecast["predictions_ml"].items()
        }
        identifier(forecast["site_id"])
        assessment, target = (
            number(forecast["assessment_day"]),
            number(forecast["target_day"]),
        )
        if target != assessment + horizon:
            raise ValueError(
                "Forecast target does not match the locked nominal horizon"
            )
        outcome = indexed[forecast["patient_id"]]
        for field in ("death_day", "transplant_day"):
            if outcome.get(field) is not None and number(outcome[field]) <= assessment:
                raise ValueError("Terminal event precedes the forecast landmark")
        if (
            outcome.get("last_contact_day") is not None
            and number(outcome["last_contact_day"]) < assessment
        ):
            raise ValueError("Last contact precedes the forecast landmark")
        selected, status = select_outcome(outcome, target, window)
        flow[status] += 1
        a, b = values[primary], values[reference]
        separation = paired_error_difference_bounds(a, b)[1]
        all_separations.append(separation)
        confirmed_alive_native = (
            outcome["vital_status_at_target"] == "alive"
            and outcome["lung_status_at_target"] == "native"
        )
        if not confirmed_alive_native:
            continue
        alive_native_separations.append(separation)
        if selected is None:
            if status != "no_fvc_in_target_window":
                raise AssertionError(
                    "Confirmed alive/native status disagrees with outcome selection"
                )
            missing_separations.append(separation)
            missing_reasons[outcome["missing_reason"] or "not_reported"] += 1
        else:
            y = selected["fvc_ml"]
            delta = abs(a - y) - abs(b - y)
            if not math.isfinite(delta):
                raise ValueError("Paired absolute-error arithmetic overflowed")
            observed_delta.append(delta)
            observed_separations.append(separation)

    n_alive, n_observed, n_missing = (
        len(alive_native_separations),
        len(observed_delta),
        len(missing_separations),
    )
    if n_observed + n_missing != n_alive or sum(flow.values()) != len(predictions):
        raise AssertionError("Patient denominators do not reconcile")
    observed_sum, missing_capacity = (
        math.fsum(observed_delta),
        math.fsum(missing_separations),
    )
    bounds = (
        [
            (observed_sum - missing_capacity) / n_alive,
            (observed_sum + missing_capacity) / n_alive,
        ]
        if n_alive
        else None
    )
    grid = (
        [
            {
                "assumed_signed_fraction": fraction,
                "assumed_missing_mean_paired_difference_ml": fraction
                * missing_capacity
                / n_missing,
                "full_alive_native_mean_paired_delta_mae_ml": (
                    observed_sum + fraction * missing_capacity
                )
                / n_alive,
            }
            for fraction in fractions
        ]
        if n_missing
        else []
    )
    if not n_alive:
        tipping = {
            "status": "no_confirmed_alive_native_patients",
            "zero_crossing_fraction": None,
        }
    elif not n_missing:
        tipping = {"status": "no_missing_fvc", "zero_crossing_fraction": None}
    elif missing_capacity == 0:
        tipping = {
            "status": "missing_predictions_identical_so_difference_fixed",
            "zero_crossing_fraction": None,
        }
    else:
        crossing = -observed_sum / missing_capacity
        tipping = {
            "status": "zero_reachable_within_universal_bounds"
            if -1 <= crossing <= 1
            else "zero_unreachable_within_universal_bounds",
            "zero_crossing_fraction": crossing,
            "zero_crossing_within_grid_range": -1 <= crossing <= 1,
        }
    return {
        "format_version": 2,
        "analysis": "paired_missing_FVC_algebraic_sensitivity",
        "primary_arm": primary,
        "reference_arm": reference,
        "denominators": {
            "paired_forecast_patients": len(predictions),
            "confirmed_alive_native_patients": n_alive,
            "observed_in_window_fvc_patients": n_observed,
            "missing_in_window_fvc_alive_native_patients": n_missing,
            "death_before_nominal_target_patients": flow["death_before_nominal_target"],
            "transplant_before_nominal_target_patients": flow[
                "transplant_before_nominal_target"
            ],
            "unknown_target_status_without_confirmed_terminal_event_patients": flow[
                "unknown_vital_or_transplant_status_at_target"
            ],
        },
        "outcome_flow": dict(sorted(flow.items())),
        "outcome_flow_categories_mutually_exclusive": True,
        "terminal_flow_counts_are_event_incidence_counts": False,
        "missing_fvc_reason_counts": dict(sorted(missing_reasons.items())),
        "observed_complete_case_mean_paired_delta_mae_ml": _mean(observed_delta),
        "observed_paired_delta_sum_ml": observed_sum,
        "missing_pair_separation_sum_ml": missing_capacity,
        "full_alive_native_mean_paired_delta_bounds_ml": bounds,
        "mean_prediction_separation_ceiling_ml": {
            "all_paired_forecasts_prediction_only": _mean(all_separations),
            "confirmed_alive_native": _mean(alive_native_separations),
            "observed_complete_cases": _mean(observed_separations),
        },
        "signed_fraction_grid": grid,
        "tipping": tipping,
        "bounds_are_confidence_intervals": False,
        "bounds_sharp_over_unrestricted_real_missing_outcomes": True,
        "positive_fvc_support_imposed": False,
        "fvc_values_imputed": 0,
        "missing_at_random_assumed": False,
        "clinical_usefulness_or_equivalence_established": False,
        "interpretation_limits": [
            "Bounds describe the fixed paired forecast panel confirmed alive with native lungs at target; they exclude death, transplantation and unknown target status.",
            "The all-forecast separation ceiling is a prediction-only algebraic diagnostic; it does not define an FVC outcome after a terminal event.",
            "Algebraic identification bounds and fraction scenarios do not include sampling uncertainty or establish transport to other patients/sites.",
            "Fraction scenarios posit paired-error differences, not missing FVC values or a missingness mechanism; zero-crossing is not a clinical margin or significance threshold.",
            "No positivity/physiological support is imposed on missing mathematical outcomes, so universal bounds may be wider than physiologically constrained bounds.",
            "Source eligibility and prediction failures require their own flow denominator; this analysis begins with successful paired forecasts.",
        ],
    }
