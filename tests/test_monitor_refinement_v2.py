"""History isolation, temporal shrinkage, selection and saved-state safeguards."""

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lungct.monitor_refinement_v2 import (
    MonitorRefinementV2,
    choose_gate,
    gate_grid,
    innovation_forecast,
)
from lungct.regularized_fusion import RegularizedFusionPredictor
from lungct.sequential_monitor import TrajectoryMonitor


def record():
    return {
        "task": "fibrosis",
        "baseline_fvc_ml": 3000.0,
        "baseline_week": 0.0,
        "landmark_week": 0.0,
        "baseline_percent": 80.0,
        "baseline_age": 65.0,
        "baseline_sex": "Male",
        "baseline_smoking_status": "Ex-smoker",
    }


def test_static_fallback_and_future_fields_are_invariant():
    source = record()
    history = [{"week": 4.0, "fvc_ml": 2000.0}]
    pred, gain = innovation_forecast(
        source, -0.2, history, [26.0, 52.0], 4.0, gate_grid()[0]
    )
    np.testing.assert_allclose(pred, [2900.0, 2800.0], atol=1e-12)
    np.testing.assert_array_equal(gain, 0)
    contaminated = {
        **source,
        "targets": [{"week": 26.0, "fvc_ml": 9e9}],
        "prompt": "future disease",
        "patient_id": "changed",
    }
    changed, _ = innovation_forecast(
        contaminated, -0.2, history, [26.0, 52.0], 4.0, gate_grid()[0]
    )
    np.testing.assert_array_equal(changed, pred)


def test_short_history_is_shrunk_and_old_updates_decay():
    gate = {"gain": 1.0, "reliability_weeks": 8.0, "decay_weeks": 26.0}
    _, short = innovation_forecast(
        record(), 0, [{"week": 1.0, "fvc_ml": 2900}], [2.0, 53.0], 1.0, gate
    )
    _, later = innovation_forecast(
        record(), 0, [{"week": 16.0, "fvc_ml": 2900}], [17.0], 16.0, gate
    )
    assert 0 < short[1] < short[0] < later[0] < 1


@pytest.mark.parametrize(
    "history,assessment,weeks",
    [
        ([{"week": 10.0, "fvc_ml": 2800}], 4.0, [12.0]),
        ([{"week": 4.0, "fvc_ml": 2800}, {"week": 4.0, "fvc_ml": 2700}], 4.0, [12.0]),
        ([{"week": 4.0, "fvc_ml": -1}], 4.0, [12.0]),
        ([{"week": 4.0, "fvc_ml": 2800}], 4.0, [4.0]),
    ],
)
def test_future_duplicate_invalid_or_nonfuture_values_rejected(
    history, assessment, weeks
):
    with pytest.raises(ValueError):
        innovation_forecast(record(), 0, history, weeks, assessment, gate_grid()[0])


def test_one_se_rule_can_preserve_static_despite_lower_minimum():
    candidates = [gate_grid()[0], gate_grid()[1]]
    
    errors = np.array([[100, 120, 100, 120], [98, 120, 98, 120]], float)
    choice = choose_gate(errors, [0, 1, 0, 1], candidates)
    assert choice["minimum_index"] == 1
    assert choice["selected_index"] == 0


def test_saved_model_reproduces_inference_and_rejects_state_tampering(tmp_path):
    rows = []
    for i in range(8):
        row = {
            **record(),
            "patient_id": str(i),
            "baseline_age": 60 + i,
            "targets": [
                {"week": 13.0, "elapsed_years": 0.25, "fvc_ml": 2950.0},
                {"week": 26.0, "elapsed_years": 0.5, "fvc_ml": 2900.0},
            ],
        }
        rows.append(row)
    candidate = {
        "banks": [],
        "pca_components": 0,
        "clinical_kind": "linear",
        "clinical_scale": 1.0,
        "clinical_alpha": 1.0,
        "image_kind": "none",
        "image_scale": 1.0,
        "image_alpha": None,
    }
    prior = RegularizedFusionPredictor.fit(rows, {}, candidate, "cpu")
    monitor = TrajectoryMonitor(
        {
            "baseline_sd_ml": 80,
            "slope_sd_ml_year": 100,
            "diffusion_sd_ml_year_1_5": 100,
            "measurement_sd_ml": 80,
        }
    )
    model = MonitorRefinementV2(
        prior,
        monitor,
        {"1": [1, 0, 0], "2": [1, 0, 0]},
        {"1": gate_grid()[1], "2": gate_grid()[1]},
    )
    directory = tmp_path / "model"
    model.save(directory, {"synthetic_test": True})
    loaded = MonitorRefinementV2.load(directory)
    history = [{"week": 4.0, "fvc_ml": 2980.0}]
    expected = model.predict(rows[0], {}, history, [13.0, 26.0], 4.0)
    assert loaded.predict(rows[0], {}, history, [13.0, 26.0], 4.0) == expected
    poisoned = deepcopy(rows[0])
    poisoned["targets"] = [{"week": 13.0, "fvc_ml": 1e9}]
    poisoned["prompt"] = "Leaked future information"
    assert loaded.predict(poisoned, {}, history, [13.0, 26.0], 4.0) == expected
    (directory / "update_state.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        MonitorRefinementV2.load(directory)
