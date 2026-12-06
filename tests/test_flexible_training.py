"""Independent curve-target arithmetic and frozen-classifier evaluation checks."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_flexible_trajectory import (
    analytic_training_floors,
    curve_basis_numpy,
    evaluate_head,
    targets_for_records,
)


def test_nodal_basis_anchor_quarters_and_constant_endpoint():
    times = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5])
    expected = np.array(
        [
            [0, 0, 0, 0],
            [0.5, 0, 0, 0],
            [1, 0, 0, 0],
            [0.5, 0.5, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
        ]
    )
    np.testing.assert_allclose(curve_basis_numpy(times, [0.25, 0.5, 0.75, 1]), expected)


def test_oracle_uses_training_target_shape_not_parent_slope_limit():
    r = {
        "patient_id": "curve",
        "task": "fibrosis",
        "baseline_fvc_ml": 3000,
        "targets": [
            {"elapsed_years": t, "fvc_ml": y}
            for t, y in zip([0.25, 0.5, 0.75, 1], [2900, 2600, 2700, 2500], strict=True)
        ],
    }
    oracle = analytic_training_floors([r], [-0.2], [0.25, 0.5, 0.75, 1])
    assert oracle["linear_patient_rmse_floor_ml"] > 50
    assert oracle["curve_patient_rmse_floor_ml"] < 1e-8
    assert "UNBOUNDED" in oracle["scope"]


def test_curve_metrics_weight_patients_and_keep_copd_decisions_frozen():
    records = [
        {
            "patient_id": "a",
            "task": "fibrosis",
            "baseline_fvc_ml": 3000,
            "targets": [{"week": 13, "elapsed_years": 0.25, "fvc_ml": 3000}] * 10,
        },
        {
            "patient_id": "b",
            "task": "fibrosis",
            "baseline_fvc_ml": 2000,
            "targets": [{"week": 13, "elapsed_years": 0.25, "fvc_ml": 1800}],
        },
        {"patient_id": "c", "task": "copd", "label": 0},
        {"patient_id": "d", "task": "copd", "label": 1},
    ]
    head = torch.nn.Linear(2, 4)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    cache = {
        "features": torch.zeros(4, 2),
        "base_slope": torch.zeros(4),
        "copd_logit": torch.tensor([0.0, 0.0, -2.0, 2.0]),
    }
    targets = targets_for_records(records, [0.25, 0.5, 0.75, 1], torch.device("cpu"))
    cfg = {
        "fvc_scale_ml": 250.0,
        "copd_loss_scale": np.log(2),
        "max_correction_liters": 2.0,
    }
    initial = evaluate_head(head, cache, targets, records, cfg, 0, None)
    assert initial["fibrosis_patient_mae_ml"] == 100
    assert initial["copd_auroc"] == 1
    with torch.no_grad():
        head.bias.fill_(0.1)
    changed = evaluate_head(head, cache, targets, records, cfg, 1, None)
    assert changed["fibrosis_patient_mae_ml"] != initial["fibrosis_patient_mae_ml"]
    for key in ["copd_bce", "copd_auroc", "copd_accuracy_05"]:
        assert changed[key] == initial[key]
