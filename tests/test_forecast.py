"""Time-order, replicate and weighting checks for small FVC slope models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.forecast import (
    SlopeHead,
    build_landmark_rows,
    forecast_fvc,
    forecast_metrics,
    patient_weighted_mse,
)


def frame(weeks, fvc, patient="a"):
    return pd.DataFrame(
        {
            "Patient": patient,
            "Weeks": weeks,
            "FVC": fvc,
            "Percent": 80.0,
            "Age": 60.0,
            "Sex": "Male",
            "SmokingStatus": "Ex-smoker",
        }
    )


def test_latest_pre_ct_baseline_and_strict_future_landmark():
    values = frame([-20, -4, 0, 8, 52], [3200, 3100, 3000, 2900, 2800])
    records, exclusions = build_landmark_rows(values)
    assert not exclusions
    record = records[0]
    assert record["baseline_week"] == record["landmark_week"] == 0
    assert record["baseline_fvc_ml"] == 3000
    assert [target["week"] for target in record["targets"]] == [8, 52]


def test_negative_baseline_never_turns_pre_ct_visits_into_targets():
    records, _ = build_landmark_rows(frame([-20, -4, 8], [3200, 3100, 2900]))
    record = records[0]
    assert record["baseline_week"] == -4 and record["landmark_week"] == 0
    assert record["targets"][0]["elapsed_years"] == pytest.approx(12 / 52)
    assert [target["week"] for target in record["targets"]] == [8]


def test_no_pre_ct_measurement_uses_delayed_observed_landmark():
    records, _ = build_landmark_rows(frame([7, 19, 59], [3000, 2900, 2700]))
    assert records[0]["baseline_week"] == records[0]["landmark_week"] == 7
    assert [target["week"] for target in records[0]["targets"]] == [19, 59]
    assert records[0]["targets"][1]["elapsed_years"] == 1


def test_future_covariates_never_replace_baseline_or_drop_valid_targets():
    values = frame([-2, 4, 8], [3000, 2950, 2900])
    original, _ = build_landmark_rows(values)
    values.loc[1:, "Age"] = np.nan
    values.loc[1:, "Percent"] = np.nan
    values.loc[1:, "Sex"] = "Female"
    values.loc[1:, "SmokingStatus"] = "Currently smokes"
    changed, _ = build_landmark_rows(values)
    baseline_keys = [key for key in original[0] if key.startswith("baseline")]
    assert {key: original[0][key] for key in baseline_keys} == {
        key: changed[0][key] for key in baseline_keys
    }
    assert [r["fvc_ml"] for r in original[0]["targets"]] == [
        r["fvc_ml"] for r in changed[0]["targets"]
    ]


def test_duplicate_week_aggregation_is_deterministic_under_shuffle():
    values = frame([5, 5, 17, 17, 57], [3000, 3200, 2800, 3000, 2700])
    values["Percent"] = [80, 84, 76, 78, 75]
    records, excluded = build_landmark_rows(values)
    shuffled, shuffled_excluded = build_landmark_rows(
        values.sample(frac=1, random_state=43)
    )
    assert records == shuffled and excluded == shuffled_excluded
    record = records[0]
    assert record["baseline_fvc_ml"] == 3100 and record["baseline_percent"] == 82
    assert (
        record["baseline_source_rows"] == [0, 1]
        and record["baseline_replicate_count"] == 2
    )
    assert record["targets"][0]["fvc_ml"] == 2900
    assert record["targets"][0]["source_rows"] == [2, 3]
    assert record["targets"][0]["replicate_count"] == 2


@pytest.mark.parametrize(
    "column,value", [("Age", 61), ("Sex", "Female"), ("SmokingStatus", "Never smoked")]
)
def test_conflicting_baseline_replicate_covariates_rejected(column, value):
    values = frame([0, 0, 5], [3000, 3100, 2900])
    values.loc[1, column] = value
    with pytest.raises(ValueError, match="Conflicting baseline"):
        build_landmark_rows(values)


def test_no_future_measurement_is_explicitly_excluded():
    records, exclusions = build_landmark_rows(frame([-5, -1], [3000, 2950]))
    assert not records
    assert exclusions[0]["reason"] == "no_measurement_after_landmark"
    assert exclusions[0]["landmark_week"] == 0


def test_nonfinite_measurement_or_baseline_input_rejected():
    values = frame([0, 5], [3000, np.nan])
    with pytest.raises(ValueError, match="finite"):
        build_landmark_rows(values)
    values = frame([0, 5], [3000, 2900])
    values.loc[0, "Percent"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        build_landmark_rows(values)


def test_patient_weighting_is_not_visit_weighting_and_remains_differentiable():
    prediction = torch.tensor([1.0, 1.0, 1.0, 3.0], requires_grad=True)
    target = torch.zeros(4)
    patients = torch.tensor([0, 0, 0, 1])
    loss = patient_weighted_mse(prediction, target, patients)
    assert loss.item() == 5  
    loss.backward()
    assert prediction.grad.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 3])
    metrics = forecast_metrics(prediction, target, ["a", "a", "a", "b"])
    assert metrics["mae_ml"] == 2
    assert metrics["rmse_ml"] == pytest.approx(np.sqrt(5))
    assert metrics["mean_patient_rmse_ml"] == 2


def test_slope_units_and_actual_head_update_without_image_gradient():
    slope = torch.tensor([-0.2])
    assert (
        forecast_fvc(
            slope, torch.tensor([3000.0]), torch.tensor([-4.0]), torch.tensor([48.0])
        ).item()
        == 2800
    )
    model = SlopeHead(5, hidden=4)
    values = torch.randn(3, 5, requires_grad=True)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(values).square().mean().backward()
    assert values.grad is None
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    optimizer.step()
    assert any(not torch.equal(p, before[n]) for n, p in model.named_parameters())
