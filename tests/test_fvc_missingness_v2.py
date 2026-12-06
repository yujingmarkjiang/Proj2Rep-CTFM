"""Independent algebra, missing-FVC denominators, and assumption sensitivity."""

from __future__ import annotations

import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.fvc_missingness_v2 import (
    paired_error_difference_bounds,
    paired_missingness_sensitivity,
)


def protocol():
    return {
        "arms": {"CT": "unused", "text": "unused"},
        "primary_arm": "CT",
        "reference_arm": "text",
        "forecast_days": 182,
        "outcome_window_days": 28,
    }


def forecast(patient, a, b):
    return {
        "patient_id": patient,
        "site_id": "A",
        "assessment_day": 80,
        "target_day": 262,
        "predictions_ml": {"CT": a, "text": b, "latest_fvc": 2500},
    }


def outcome(patient, y=None, **changes):
    return {
        "patient_id": patient,
        "measurements": [] if y is None else [{"day": 262, "fvc_ml": y}],
        "death_day": None,
        "transplant_day": None,
        "last_contact_day": 500,
        "missing_reason": None if y is not None else "lost_followup",
        "vital_status_at_target": "alive",
        "lung_status_at_target": "native",
        **changes,
    }


@pytest.mark.parametrize(
    "a,b", [(1, 4), (4, 1), (5, 5), (-10, -5), (-5, 8), (3000, 3001)]
)
def test_reverse_triangle_bounds_hold_and_are_attained_on_independent_outcome_grid(
    a, b
):
    lower, upper = paired_error_difference_bounds(a, b)
    y = np.r_[np.linspace(min(a, b) - 100, max(a, b) + 100, 2001), a, b]
    differences = np.abs(a - y) - np.abs(b - y)
    assert differences.min() == pytest.approx(lower)
    assert differences.max() == pytest.approx(upper)
    assert np.all(differences >= lower - 1e-12)
    assert np.all(differences <= upper + 1e-12)


def asymmetric_panel():
    predictions = [
        forecast("O", 2400, 2420),
        forecast("M1", 2450, 2400),
        forecast("M2", 2220, 2200),
    ]
    outcomes = [outcome("O", 2400), outcome("M1"), outcome("M2")]
    return predictions, outcomes


def test_asymmetric_missing_panel_uses_all_alive_native_patients_once():
    predictions, outcomes = asymmetric_panel()
    result = paired_missingness_sensitivity(predictions, outcomes, protocol())
    assert result["denominators"]["confirmed_alive_native_patients"] == 3
    assert result["denominators"]["observed_in_window_fvc_patients"] == 1
    assert result["denominators"]["missing_in_window_fvc_alive_native_patients"] == 2
    assert result["observed_complete_case_mean_paired_delta_mae_ml"] == -20
    assert result["full_alive_native_mean_paired_delta_bounds_ml"] == pytest.approx(
        [-30, 50 / 3]
    )
    assert (
        result["mean_prediction_separation_ceiling_ml"]["confirmed_alive_native"] == 30
    )
    assert result["missing_fvc_reason_counts"] == {"lost_followup": 2}
    assert result["tipping"]["zero_crossing_fraction"] == pytest.approx(2 / 7)
    grid = result["signed_fraction_grid"]
    assert grid[0]["full_alive_native_mean_paired_delta_mae_ml"] == -30
    assert grid[-1]["full_alive_native_mean_paired_delta_mae_ml"] == pytest.approx(
        50 / 3
    )
    zero_assumption = next(x for x in grid if x["assumed_signed_fraction"] == 0)
    assert zero_assumption[
        "full_alive_native_mean_paired_delta_mae_ml"
    ] == pytest.approx(-20 / 3)


def test_full_panel_bounds_cover_independent_all_combinations_of_missing_fvc_and_are_sharp():
    predictions, outcomes = asymmetric_panel()
    lower, upper = paired_missingness_sensitivity(predictions, outcomes, protocol())[
        "full_alive_native_mean_paired_delta_bounds_ml"
    ]
    completed_means = []
    for y1, y2 in itertools.product([100, 2200, 2220, 2400, 2450, 5000], repeat=2):
        delta1 = abs(2450 - y1) - abs(2400 - y1)
        delta2 = abs(2220 - y2) - abs(2200 - y2)
        completed_means.append((-20 + delta1 + delta2) / 3)
    assert min(completed_means) == pytest.approx(lower)
    assert max(completed_means) == pytest.approx(upper)
    assert all(lower <= value <= upper for value in completed_means)


def test_terminal_and_unknown_statuses_do_not_inflate_missing_fvc_bounds():
    predictions, outcomes = asymmetric_panel()
    expected = paired_missingness_sensitivity(predictions, outcomes, protocol())
    predictions += [
        forecast("D", 9000, 1),
        forecast("T", 8000, 1),
        forecast("U", 7000, 1),
    ]
    outcomes += [
        outcome("D", death_day=200, vital_status_at_target="dead"),
        outcome("T", transplant_day=200, lung_status_at_target="transplanted"),
        outcome("U", vital_status_at_target="unknown"),
    ]
    result = paired_missingness_sensitivity(predictions, outcomes, protocol())
    denominators = result["denominators"]
    assert denominators["paired_forecast_patients"] == 6
    assert denominators["confirmed_alive_native_patients"] == 3
    assert denominators["death_before_nominal_target_patients"] == 1
    assert denominators["transplant_before_nominal_target_patients"] == 1
    assert (
        denominators["unknown_target_status_without_confirmed_terminal_event_patients"]
        == 1
    )
    assert (
        result["full_alive_native_mean_paired_delta_bounds_ml"]
        == expected["full_alive_native_mean_paired_delta_bounds_ml"]
    )
    assert (
        result["missing_pair_separation_sum_ml"]
        == expected["missing_pair_separation_sum_ml"]
    )
    assert result["fvc_values_imputed"] == 0
    assert sum(result["outcome_flow"].values()) == 6


def test_unknown_status_with_observed_fvc_is_still_outside_confirmed_denominator():
    result = paired_missingness_sensitivity(
        [forecast("U", 2400, 2500)],
        [outcome("U", 2450, lung_status_at_target="unknown")],
        protocol(),
    )
    assert result["denominators"]["confirmed_alive_native_patients"] == 0
    assert result["full_alive_native_mean_paired_delta_bounds_ml"] is None
    assert result["observed_complete_case_mean_paired_delta_mae_ml"] is None
    assert result["signed_fraction_grid"] == []


def test_terminal_flow_uses_v1_death_priority_instead_of_counting_event_incidence():
    result = paired_missingness_sensitivity(
        [forecast("D", 2400, 2500)],
        [
            outcome(
                "D",
                death_day=200,
                transplant_day=180,
                last_contact_day=200,
                vital_status_at_target="dead",
                lung_status_at_target="transplanted",
            )
        ],
        protocol(),
    )
    assert result["denominators"]["death_before_nominal_target_patients"] == 1
    assert result["denominators"]["transplant_before_nominal_target_patients"] == 0
    assert result["outcome_flow_categories_mutually_exclusive"] is True
    assert result["terminal_flow_counts_are_event_incidence_counts"] is False


def test_identical_missing_predictions_fix_difference_without_imputing_fvc():
    result = paired_missingness_sensitivity(
        [forecast("O", 2400, 2420), forecast("M", 2500, 2500)],
        [outcome("O", 2400), outcome("M")],
        protocol(),
    )
    assert result["full_alive_native_mean_paired_delta_bounds_ml"] == [-10, -10]
    assert result["observed_complete_case_mean_paired_delta_mae_ml"] == -20
    assert (
        result["tipping"]["status"]
        == "missing_predictions_identical_so_difference_fixed"
    )
    assert result["bounds_are_confidence_intervals"] is False
    assert result["clinical_usefulness_or_equivalence_established"] is False


def test_no_observed_fvc_does_not_invent_a_complete_case_effect():
    result = paired_missingness_sensitivity(
        [forecast("M", 2400, 2500)], [outcome("M")], protocol()
    )
    assert result["observed_complete_case_mean_paired_delta_mae_ml"] is None
    assert result["full_alive_native_mean_paired_delta_bounds_ml"] == [-100, 100]
    assert result["tipping"]["zero_crossing_fraction"] == 0


def test_no_missing_fvc_collapses_bounds_to_the_observed_mean():
    result = paired_missingness_sensitivity(
        [forecast("A", 2400, 2500), forecast("B", 2400, 2500)],
        [outcome("A", 2400), outcome("B", 2500)],
        protocol(),
    )
    assert result["full_alive_native_mean_paired_delta_bounds_ml"] == [0, 0]
    assert result["signed_fraction_grid"] == []
    assert result["tipping"]["status"] == "no_missing_fvc"


def test_unreachable_zero_is_distinguished_from_assumed_zero_difference():
    result = paired_missingness_sensitivity(
        [forecast("O", 2400, 2500), forecast("M", 2400, 2401)],
        [outcome("O", 2400), outcome("M")],
        protocol(),
    )
    assert result["tipping"]["zero_crossing_fraction"] == 100
    assert result["tipping"]["zero_crossing_within_grid_range"] is False
    assert result["full_alive_native_mean_paired_delta_bounds_ml"][1] < 0


@pytest.mark.parametrize(
    "grid", [(-0.5, 0, 1), (-1, 1), (-1, 0, 0, 1), (-1, 0, 2), (1, 0, -1)]
)
def test_fraction_assumptions_cannot_hide_endpoints_or_repeat_or_exceed_bounds(grid):
    predictions, outcomes = asymmetric_panel()
    with pytest.raises(ValueError, match="Prespecified grid"):
        paired_missingness_sensitivity(
            predictions, outcomes, protocol(), fraction_grid=grid
        )


def test_duplicate_or_incomplete_patient_panels_are_errors():
    predictions, outcomes = asymmetric_panel()
    with pytest.raises(ValueError, match="Every forecast"):
        paired_missingness_sensitivity(predictions, outcomes[:-1], protocol())
    with pytest.raises(ValueError, match="Duplicate"):
        paired_missingness_sensitivity(
            predictions + predictions[:1], outcomes, protocol()
        )


def test_future_or_terminal_inconsistencies_use_the_unchanged_v1_guards():
    predictions, outcomes = asymmetric_panel()
    predictions[0]["target_day"] += 1
    with pytest.raises(ValueError, match="nominal horizon"):
        paired_missingness_sensitivity(predictions, outcomes, protocol())
    predictions[0]["target_day"] -= 1
    outcomes[0].update(death_day=300, vital_status_at_target="dead")
    with pytest.raises(ValueError, match="after target"):
        paired_missingness_sensitivity(predictions, outcomes, protocol())


def test_results_are_reproducible_json_safe_and_do_not_mutate_inputs():
    predictions, outcomes = asymmetric_panel()
    before = copy.deepcopy((predictions, outcomes))
    a = paired_missingness_sensitivity(predictions, outcomes, protocol())
    b = paired_missingness_sensitivity(
        list(reversed(predictions)), list(reversed(outcomes)), protocol()
    )
    assert a == b
    assert (predictions, outcomes) == before
    json.dumps(a, allow_nan=False)
    assert a["missing_at_random_assumed"] is False
    assert a["positive_fvc_support_imposed"] is False


@pytest.mark.parametrize("a,b", [(float("nan"), 1), (True, 1), (1e308, -1e308)])
def test_invalid_or_overflowing_predictions_are_not_reported_as_finite_bounds(a, b):
    with pytest.raises((ValueError, TypeError)):
        paired_error_difference_bounds(a, b)
