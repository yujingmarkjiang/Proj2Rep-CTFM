"""Patient independence, nominal timing, and honest precision-planning guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan_external_validation import (
    anticipated_half_width,
    interval_operating_characteristics,
    landmark_case,
    minimum_evaluable_n,
    paired_patient_difference,
    recruitment_target,
    simulate_intervals,
    training_records,
    verify_fold_exclusion,
)


def row(weeks=(5, 7, 29, 37)):
    return {
        "task": "fibrosis",
        "split": "train",
        "patient_id": "a",
        "baseline_week": -4,
        "landmark_week": 0,
        "baseline_fvc_ml": 3000,
        "targets": [{"week": w, "fvc_ml": 2800 - 5 * i} for i, w in enumerate(weeks)],
    }


def test_nominal_forecast_is_fixed_and_window_tie_chooses_earlier():
    case, reason = landmark_case(row())
    assert reason is None
    assert case["assessment_week"] == 7
    assert case["prediction_week"] == 33
    assert case["targets"][0]["week"] == 29
    assert [x["week"] for x in case["history"]] == [5, 7]
    shifted, _ = landmark_case(row((5, 7, 32, 36)))
    assert shifted["prediction_week"] == case["prediction_week"]
    assert shifted["targets"][0]["week"] == 32


def test_support_is_from_initial_assessment_and_actual_window_does_not_set_horizon():
    record = row((20, 25, 55))
    record["baseline_week"] = -10
    case, reason = landmark_case(record)
    assert reason is None
    assert case["prediction_week"] == 51
    assert case["targets"][0]["week"] == 55
    
    assert case["prediction_week"] <= record["landmark_week"] + 52
    case, reason = landmark_case(row((20, 27, 53)))
    assert case is None
    assert reason == "nominal_forecast_beyond_initial_assessment_support"


@pytest.mark.parametrize(
    ("weeks", "reason"),
    [
        ((5,), "fewer_than_two_post_baseline_pfts"),
        ((5, 7), "no_measurement_after_second_pft"),
        ((5, 7, 10), "followup_ends_before_window"),
        ((5, 7, 40), "first_future_measurement_after_window"),
        ((5, 7, 15, 45), "measurements_skip_window"),
    ],
)
def test_every_unusable_target_has_a_reason(weeks, reason):
    case, observed = landmark_case(row(weeks))
    assert case is None
    assert observed == reason


def test_more_visits_do_not_manufacture_more_patient_observations():
    first = paired_patient_difference([10, -30], [15, -40])
    duplicated = paired_patient_difference([10, -30] * 100, [15, -40] * 100)
    assert first == duplicated == -7.5
    assert np.mean([first, 20]) == 6.25  
    with pytest.raises(ValueError, match="matched"):
        paired_patient_difference([1], [1, 2])


def test_training_reader_rejects_reused_validation_and_duplicate_identities(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps({**row(), "split": "validation"}) + "\n")
    with pytest.raises(ValueError, match="training partition"):
        training_records(path, expected=1)
    path.write_text((json.dumps(row()) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        training_records(path, expected=2)


def test_prior_exclusion_checks_the_patient_not_only_the_fold_label():
    receipts = [
        {"fold": 0, "fitting_patient_ids": ["b"], "held_out_patient_ids": ["a"]},
        {"fold": 1, "fitting_patient_ids": ["a"], "held_out_patient_ids": ["b"]},
    ]
    verify_fold_exclusion(["a", "b"], [0, 1], receipts)
    receipts[0]["fitting_patient_ids"].append("a")
    with pytest.raises(ValueError, match="patient exclusion"):
        verify_fold_exclusion(["a", "b"], [0, 1], receipts)


def test_precision_n_is_a_bound_not_a_rounded_rule_of_thumb():
    required = minimum_evaluable_n(50, 10)
    assert anticipated_half_width(50, required) <= 10
    assert anticipated_half_width(50, required - 1) > 10
    wider_variance = minimum_evaluable_n(100, 10)
    assert 3.8 < wider_variance / required < 4.1
    assert recruitment_target(required, 0.2) == int(np.ceil(required / 0.8))


def test_more_patients_cannot_remove_uncertainty_from_few_correlated_sites():
    assert minimum_evaluable_n(50, 5, sites=8, site_icc=0.05) is None
    assert anticipated_half_width(50, 8_000_000, sites=8, site_icc=0.05) > 9
    n = minimum_evaluable_n(50, 15, sites=8, site_icc=0.05)
    assert n % 8 == 0
    assert anticipated_half_width(50, n, 8, 0.05) <= 15
    assert anticipated_half_width(50, n - 8, 8, 0.05) > 15
    assert recruitment_target(80, 0.3, 8) == 120


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"site_icc": 0.05}, "needs a specified"),
        ({"sites": 2, "site_icc": 0.05}, "balanced sites"),
        ({"sites": 8, "site_icc": -1}, "Invalid"),
    ],
)
def test_invalid_site_assumptions_fail(kwargs, message):
    with pytest.raises(ValueError, match=message):
        anticipated_half_width(50, 100, **kwargs)


def test_null_and_effect_simulations_center_the_pool_and_retain_mc_uncertainty():
    pool = np.r_[np.arange(-25, 26), 50, -60]
    first = simulate_intervals(pool, 50, 200, 4000, 17)
    shifted_pool = simulate_intervals(pool + 1234, 50, 200, 4000, 17)
    np.testing.assert_allclose(first, shifted_pool, atol=1e-12)
    null = interval_operating_characteristics(*first, effect_ml=0)
    effect = interval_operating_characteristics(*first, effect_ml=-20)
    assert 0.93 < null["coverage_95"] < 0.97
    assert 0.03 < null["probability_ci_excludes_zero_either_direction"] < 0.07
    assert effect["probability_ci_entirely_below_zero"] > 0.99
    assert effect["coverage_95"] == null["coverage_95"]
    assert effect["mean_half_width_ml"] == null["mean_half_width_ml"]
    assert null["coverage_mcse"] > 0


def test_site_aware_simulation_has_finite_site_uncertainty_and_null_coverage():
    pool = np.arange(-25, 26)
    clustered = simulate_intervals(pool, 50, 800, 4000, 19, sites=8, site_icc=0.05)
    independent = simulate_intervals(pool, 50, 800, 4000, 19)
    operating = interval_operating_characteristics(*clustered, effect_ml=0)
    assert 0.93 < operating["coverage_95"] < 0.97
    assert np.mean(clustered[1]) > 2 * np.mean(independent[1])
