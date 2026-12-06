"""Paired uncertainty uses patients, while oracle results remain fitting-only."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_forecast_improvements import (
    paired_patient_comparison,
    patient_metrics,
    training_temporal_diagnostics,
)
from report_forecast_improvement_audit import (
    interval_reliability,
    verify_matched_panels,
)


def metrics(offset=0):
    return patient_metrics(
        [
            {
                "patient_id": "a",
                "mae_ml": 10 + offset,
                "mse_ml2": (10 + offset) ** 2,
                "visits": 1,
            },
            {
                "patient_id": "b",
                "mae_ml": 100 + offset,
                "mse_ml2": (100 + offset) ** 2,
                "visits": 8,
            },
        ]
    )


def test_bootstrap_preserves_pairing_and_equal_patient_weight():
    result = paired_patient_comparison(metrics(), metrics(10), draws=1000, seed=123)
    
    assert result["delta_mae_candidate_minus_reference_ml"] == -10
    assert result["delta_mae_patient_bootstrap_CI95_ml"] == [-10, -10]
    assert result["candidate_mae_ml"] == 55
    assert result["reference_mae_ml"] == 65
    assert result["candidate_rmse_ml"] == pytest.approx(np.sqrt((100 + 10000) / 2))
    assert result == paired_patient_comparison(
        metrics(), metrics(10), draws=1000, seed=123
    )


def test_identical_fixed_models_have_zero_paired_differences():
    result = paired_patient_comparison(metrics(), metrics(), draws=500)
    assert result["delta_rmse_candidate_minus_reference_ml"] == 0
    assert result["delta_rmse_patient_bootstrap_CI95_ml"] == [0, 0]


def test_duplicate_landmarks_cannot_be_treated_as_independent_patients():
    with pytest.raises(ValueError, match="Duplicate patient"):
        patient_metrics(
            [
                {"patient_id": "same", "mae_ml": 10, "mse_ml2": 100},
                {"patient_id": "same", "mae_ml": 20, "mse_ml2": 400},
            ]
        )


def test_comparison_requires_matching_patients_and_visit_counts():
    changed = copy.deepcopy(metrics())
    changed["b"]["visits"] = 7
    with pytest.raises(ValueError, match="visit counts"):
        paired_patient_comparison(metrics(), changed)
    changed = metrics()
    changed["other"] = changed.pop("b")
    with pytest.raises(ValueError, match="same two or more"):
        paired_patient_comparison(metrics(), changed)


@pytest.mark.parametrize(
    "mae,mse,visits",
    [(np.nan, 100, 1), (-10, 100, 1), (20, 10, 1), (10, 100, 0)],
)
def test_invalid_reported_patient_losses_rejected(mae, mse, visits):
    with pytest.raises(ValueError, match="Invalid patient"):
        patient_metrics(
            [{"patient_id": "a", "mae_ml": mae, "mse_ml2": mse, "visits": visits}]
        )


def temporal_records():
    times = [0.25, 0.5, 1.0]
    output = []
    for i in range(2):
        baseline = 3000 + 100 * i
        output.append(
            {
                "patient_id": f"p{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_fvc_ml": baseline,
                "baseline_percent": 80,
                "baseline_week": -4,
                "landmark_week": 0,
                "targets": [
                    {
                        "week": 52 * t - 4,
                        "elapsed_years": t,
                        "fvc_ml": baseline
                        + 1000 * (-0.1 * t + 0.2 * (1 - np.exp(-t / 0.25))),
                    }
                    for t in times
                ],
            }
        )
    return output


def test_target_fitted_oracle_identifies_curve_capacity_but_not_forecasting():
    report = training_temporal_diagnostics(temporal_records(), tau_weeks=[13.0])
    summary = report["summary"]
    assert summary["patients"] == 2
    assert summary["future_measurements"] == 6
    assert summary["two_scale_oracles"]["13.0"]["target_fitted_patient_RMSE_ml"] < 1e-8
    assert summary["two_scale_oracles"]["13.0"]["target_fitted_patient_MAE_ml"] < 1e-8
    assert summary["linear_MAE_oracle_patient_MAE_ml"] > 1
    assert "unattainable oracle" in report["scope"]


def test_oracle_never_accepts_validation_rows_or_corrupted_elapsed_time():
    records = temporal_records()
    records[0]["split"] = "validation"
    with pytest.raises(ValueError, match="fitting fibrosis"):
        training_temporal_diagnostics(records)
    records = temporal_records()
    records[0]["targets"][0]["elapsed_years"] += 1
    with pytest.raises(ValueError, match="elapsed time"):
        training_temporal_diagnostics(records)


def test_interval_replay_coverage_resamples_whole_patient_panels():
    rows = [
        {
            "model_based_visit_coverage": 0,
            "model_based_trajectory_covered": False,
            "mean_band_width_ml": 200,
        },
        {
            "model_based_visit_coverage": 1,
            "model_based_trajectory_covered": True,
            "mean_band_width_ml": 400,
        },
    ]
    result = interval_reliability(rows, seed=7, draws=500)
    assert result["patient_mean_pointwise_coverage"] == 0.5
    assert result["complete_trajectory_coverage"] == 0.5
    assert result["mean_patient_band_width_ml"] == 300
    assert result["clinical_coverage_established"] is False
    assert "not90% simultaneous" in result["nominal_band"]


def matched_example():
    result = {}
    for count in range(3):
        result[f"matched_updates_{count}"] = {
            "patient_predictions": {
                name: [
                    {
                        "patient_id": "p1",
                        "forecast_weeks": [20, 30],
                        "observed_fvc_ml": [3000, 2950],
                        "visits": 2,
                        "assessment_week": count * 5,
                    }
                ]
                for name in [
                    "static_clinical",
                    "static_fusion",
                    "recent_fvc",
                    "recent_two_slope",
                    "updated_clinical",
                    "updated_fusion",
                ]
            }
        }
    return result


def test_comparison_audit_requires_same_raw_future_week_and_value_identities():
    evaluation = matched_example()
    assert verify_matched_panels(evaluation)[
        "all_three_states_and_six_methods_match_exactly"
    ]
    evaluation["matched_updates_2"]["patient_predictions"]["updated_fusion"][0][
        "forecast_weeks"
    ][0] = 21
    with pytest.raises(ValueError, match="identity changed"):
        verify_matched_panels(evaluation)


def test_comparison_audit_rejects_future_before_updated_assessment():
    evaluation = matched_example()
    evaluation["matched_updates_2"]["patient_predictions"]["updated_fusion"][0][
        "assessment_week"
    ] = 20
    with pytest.raises(ValueError, match="did not follow"):
        verify_matched_panels(evaluation)
