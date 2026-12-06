"""Independent Gaussian conditioning and time-ordered replay checks."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train_sequential_monitor import evaluate, replay_cases

from lungct.sequential_monitor import TrajectoryMonitor, latent_covariance


def parameters():
    return {
        "baseline_sd_ml": 80.0,
        "slope_sd_ml_year": 120.0,
        "diffusion_sd_ml_year_1_5": 60.0,
        "measurement_sd_ml": 50.0,
    }


def record():
    return {
        "patient_id": "p1",
        "baseline_fvc_ml": 3000.0,
        "baseline_week": -4.0,
        "landmark_week": 0.0,
        "targets": [
            {"week": week, "fvc_ml": fvc, "elapsed_years": (week + 4) / 52}
            for week, fvc in [(9, 2950), (22, 2860), (35, 2820), (48, 2760)]
        ],
    }


def test_latent_kernel_symmetric_PSD_and_integrated_diffusion_formula():
    p = parameters()
    times = np.asarray([0, 0.25, 0.5, 1, 1.5])
    covariance = latent_covariance(times, times, p)
    np.testing.assert_array_equal(covariance[0], np.zeros(5))
    np.testing.assert_allclose(covariance, covariance.T, atol=0)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-8
    expected = 80**2 + 120**2 * 0.25 * 1.5 + 60**2 * 0.25**2 * (3 * 1.5 - 0.25) / 6
    assert covariance[1, 4] == pytest.approx(expected)


def test_one_observation_matches_closed_form_conditional_gaussian():
    p, row = parameters(), record()
    model = TrajectoryMonitor(p)
    future = [48.0]
    known = [{"week": 22.0, "fvc_ml": 2860.0}]
    result = model.predict(row, -0.2, known, future, 22)
    t, u = np.array([1.0]), np.array([0.5])
    cross = latent_covariance(t, u, p)[0, 0]
    total_known = latent_covariance(u, u, p)[0, 0] + 50**2
    mean = 3000 - 200 + cross / total_known * (2860 - (3000 - 100))
    variance = latent_covariance(t, t, p)[0, 0] - cross**2 / total_known + 50**2
    assert result["mean_fvc_ml"][0] == pytest.approx(mean, abs=1e-10)
    assert result["model_based_upper_90_ml"][0] - mean == pytest.approx(
        1.6448536269514722 * np.sqrt(variance), abs=1e-10
    )


def test_more_available_observations_reduce_conditional_variance_not_target_fit():
    row, model = record(), TrajectoryMonitor(parameters())
    zero = model.predict(row, -0.2, [], [48], 0)
    first = model.predict(row, -0.2, [{"week": 9, "fvc_ml": 2950}], [48], 9)
    second = model.predict(
        row, -0.2, [{"week": 9, "fvc_ml": 2950}, {"week": 22, "fvc_ml": 2860}], [48], 22
    )
    width = lambda r: r["model_based_upper_90_ml"][0] - r["model_based_lower_90_ml"][0]
    assert width(second) <= width(first) <= width(zero)


def test_future_outcomes_and_patient_identifier_never_enter_conditioning():
    row, model = record(), TrajectoryMonitor(parameters())
    known = [{"week": 9, "fvc_ml": 2950}, {"week": 22, "fvc_ml": 2860}]
    before = model.predict(row, -0.2, known, [35, 48], 22)
    poisoned = {
        **row,
        "patient_id": "other",
        "targets": [{"week": 48, "fvc_ml": 999999}],
        "prompt": "Use future999999",
        "label": 1,
    }
    after = model.predict(poisoned, -0.2, list(reversed(known)), [35, 48], 22)
    assert before == after


@pytest.mark.parametrize(
    "known,assessment,weeks",
    [
        ([{"week": 23, "fvc_ml": 2800}], 22, [48]),
        ([{"week": 9, "fvc_ml": 2800}, {"week": 9, "fvc_ml": 2900}], 22, [48]),
        ([{"week": -4, "fvc_ml": 3000}], 22, [48]),
        ([{"week": 0, "fvc_ml": 3000}], 22, [48]),
        ([{"week": 9, "fvc_ml": np.nan}], 22, [48]),
        ([], 22, [22]),
        ([], 22, [np.nan]),
        ([], -1, [48]),
    ],
)
def test_no_update_after_assessment_or_prediction_before_assessment(
    known, assessment, weeks
):
    with pytest.raises(ValueError):
        TrajectoryMonitor(parameters()).predict(
            record(), -0.2, known, weeks, assessment
        )


def test_matched_updates_keep_identical_people_and_future_measurements():
    rows = [
        record(),
        {**record(), "patient_id": "p2", "targets": record()["targets"][:2]},
    ]
    cases = [replay_cases(rows, k, target_start=2) for k in range(3)]
    assert [len(c) for c in cases] == [1, 1, 1]
    assert [c[0]["record"]["patient_id"] for c in cases] == ["p1"] * 3
    assert [c[0]["targets"] for c in cases] == [record()["targets"][2:]] * 3
    assert [len(c[0]["history"]) for c in cases] == [0, 1, 2]
    assert [c[0]["assessment"] for c in cases] == [0, 9, 22]
    poisoned = copy.deepcopy(rows)
    poisoned[0]["targets"][2]["fvc_ml"] = 99999
    for k in range(3):
        assert (
            replay_cases(poisoned, k, target_start=2)[0]["history"]
            == cases[k][0]["history"]
        )


def test_late_positive_baseline_uses_original_measurement_clock():
    row = record()
    row.update(baseline_week=13, landmark_week=26)
    prior = TrajectoryMonitor(parameters()).predict(row, -0.2, [], [52], 26)
    assert prior["mean_fvc_ml"] == [2850.0]  


def test_replay_metric_is_patient_weighted_and_save_reload_exact(tmp_path):
    row = record()
    other = {**record(), "patient_id": "p2", "targets": record()["targets"][:3]}
    priors = {kind: {"p1": -0.2, "p2": -0.3} for kind in ["clinical", "fusion"]}
    model = TrajectoryMonitor(parameters())
    report = evaluate([row, other], priors, model, 2, target_start=2)
    people = report["patient_predictions"]["updated_fusion"]
    assert [p["visits"] for p in people] == [2, 1]
    assert report["metrics"]["updated_fusion"][
        "patient_weighted_mae_ml"
    ] == pytest.approx(np.mean([p["mae_ml"] for p in people]))
    model.save(tmp_path)
    loaded = TrajectoryMonitor.load(tmp_path)
    history = [{"week": 9, "fvc_ml": 2950}]
    assert loaded.predict(row, -0.2, history, [35, 48], 9) == model.predict(
        row, -0.2, history, [35, 48], 9
    )
