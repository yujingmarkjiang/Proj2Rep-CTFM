"""Descriptive baseline support never fits to a prediction request."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.prediction_support import TrainingSupport, forecast_changes


def fitted():
    return TrainingSupport.fit(
        [[50, 3000, np.nan], [60, 3500, np.nan], [70, 4000, np.nan]],
        ["age", "fvc_ml", "unreleased"],
    )


def test_ranges_and_distances_are_fitting_only_and_assessment_does_not_mutate():
    model = fitted()
    before = model.reference.copy()
    lower = model.lower.copy()
    good, outside = model.assess([[60, 3500, np.nan], [90, 4500, np.nan]])
    assert good["status"] == "within_training_reference"
    assert good["nearest_training_distance"] == 0
    assert outside["status"] == "outside_training_reference"
    assert [f["feature"] for f in outside["outside_observed_ranges"]] == [
        "age",
        "fvc_ml",
    ]
    assert outside["outside_observed_ranges"][0]["training_max"] == 70
    np.testing.assert_array_equal(before, model.reference)
    np.testing.assert_array_equal(lower, model.lower)


def test_missing_and_previously_unreleased_predictors_are_explicit():
    model = fitted()
    missing, unseen = model.assess([[np.nan, np.nan, np.nan], [60, 3500, 12]])
    assert missing["status"] == "insufficient_baseline"
    assert missing["missing_features"] == ["age", "fvc_ml", "unreleased"]
    assert unseen["features_never_observed_in_training"] == ["unreleased"]
    assert unseen["status"] == "outside_training_reference"


def test_support_artifact_roundtrip_and_invalid_scale_rejection(tmp_path):
    import json

    model = fitted()
    path = tmp_path / "support.json"
    model.save(path)
    query = [[52, 3100, np.nan], [99, 5200, np.nan]]
    assert TrainingSupport.load(path).assess(query) == model.assess(query)
    payload = json.loads(path.read_text())
    payload["scale"][0] = 0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Invalid training-reference"):
        TrainingSupport.load(path)


@pytest.mark.parametrize(
    "values,names",
    [
        ([[1, 2]], ["a", "b"]),
        ([[1], [np.inf]], ["a"]),
        ([[np.nan], [np.nan]], ["a"]),
        ([[1], [2]], ["a", "b"]),
    ],
)
def test_bad_training_inputs_rejected(values, names):
    with pytest.raises(ValueError):
        TrainingSupport.fit(values, names)


def test_assessment_rejects_infinity_and_wrong_shape():
    model = fitted()
    for values in [[[np.inf, 3000, np.nan]], [[50, 3000]], [50, 3000, np.nan]]:
        with pytest.raises(ValueError):
            model.assess(values)


def test_forecast_changes_have_correct_units_sign_and_zero_anchor():
    changes = forecast_changes(3000, [3000, 2850, 3300])
    assert changes["change_ml"] == [0, -150, 300]
    assert changes["change_percent_of_baseline"] == [0, -5, 10]
    for baseline, forecasts in [(0, [3000]), (np.nan, [3000]), (3000, [np.inf])]:
        with pytest.raises(ValueError):
            forecast_changes(baseline, forecasts)
