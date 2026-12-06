"""Objective correctness, fold-safe features and portable regularized forecasts."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.regularized_fusion import (
    RegularizedFusionPredictor,
    batched_solve,
    candidate_grid,
    clinical_features,
    patient_errors,
    select_candidate,
    slope_statistics,
)


def sample(n=24):
    random = np.random.default_rng(12)
    rows = []
    image = random.normal(size=(n, 30))
    for i in range(n):
        baseline = 2200 + 25 * i
        slope = -0.3 + 0.1 * image[i, 0]
        rows.append(
            {
                "patient_id": f"p{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_fvc_ml": baseline,
                "baseline_percent": 60 + i,
                "baseline_age": 50 + i,
                "baseline_sex": "Male" if i % 2 else "Female",
                "baseline_smoking_status": "Ex-smoker" if i % 2 else "Never smoked",
                "baseline_week": -4,
                "landmark_week": 0,
                "targets": [
                    {
                        "week": week,
                        "elapsed_years": (week + 4) / 52,
                        "fvc_ml": baseline + 1000 * slope * (week + 4) / 52,
                    }
                    for week in [13, 26, 52]
                ],
            }
        )
    return rows, {"new_dynamic_encoder": image}


def candidate(banks=(), alpha=1):
    return {
        "candidate_id": "test",
        "banks": list(banks),
        "pca_components": 4 if banks else 0,
        "clinical_kind": "linear",
        "clinical_scale": 1.0,
        "clinical_alpha": alpha,
        "image_kind": "linear" if banks else "none",
        "image_scale": 1.0,
        "image_alpha": 10.0 if banks else None,
    }


def test_dual_solve_matches_primal_patient_weighted_forecast_ridge():
    records, _ = sample()
    x = clinical_features(records)
    x = (x - x.mean(0)) / np.where(x.std(0) > 1e-8, x.std(0), 1)
    x = np.column_stack([x, np.ones(len(x))])
    w, y = slope_statistics(records)
    alpha = 3.0
    coefficients = np.linalg.solve(
        x.T @ (w[:, None] * x) + alpha * np.eye(x.shape[1]), x.T @ (w * y)
    )
    predictions, _ = batched_solve(
        (x @ x.T / alpha)[None], (x @ x.T / alpha)[None], w, y
    )
    np.testing.assert_allclose(predictions[0], x @ coefficients, atol=1e-12, rtol=1e-12)
    
    repeated = copy.deepcopy(records)
    times = np.asarray([r["elapsed_years"] for r in records[0]["targets"]])
    changes = (
        np.asarray(
            [r["fvc_ml"] - records[0]["baseline_fvc_ml"] for r in records[0]["targets"]]
        )
        / 1000
    )
    assert w[0] == pytest.approx(np.mean(times**2))
    assert y[0] == pytest.approx(np.mean(times * changes) / w[0])
    repeated[0]["targets"] = [repeated[0]["targets"][0]]
    assert patient_errors(repeated, np.full(len(repeated), -0.1)).shape == (
        1,
        len(repeated),
    )


def test_prediction_is_target_id_prompt_and_path_independent_and_baseline_anchored():
    records, banks = sample()
    model = RegularizedFusionPredictor.fit(
        records, banks, candidate(banks), metadata={"bank_order": list(banks)}
    )
    before = model.predict(records, banks, [0, 0.5, 1])
    poisoned = copy.deepcopy(records)
    for row in poisoned:
        row.update(
            targets=object(),
            label=float("nan"),
            patient_id="other",
            prompt="Future outcome:0",
            features_path="/forbidden",
            source="future",
            clinical_prior_slope=1e12,
        )
    after = model.predict(poisoned, banks, [0, 0.5, 1])
    np.testing.assert_array_equal(before["fvc_ml"], after["fvc_ml"])
    np.testing.assert_array_equal(
        before["fvc_ml"][:, 0], [r["baseline_fvc_ml"] for r in records]
    )
    assert set(before["availability_mask"]) == set(banks)


def test_missing_image_fallback_equals_separately_fitted_clinical_predictor():
    records, banks = sample()
    c = candidate(banks)
    fusion = RegularizedFusionPredictor.fit(records, banks, c)
    clinical = RegularizedFusionPredictor.fit(records, {}, candidate())
    actual = fusion.slopes(records, {})
    assert actual["clinical_fallback"].all()
    np.testing.assert_allclose(
        actual["slope_1000ml_per_year"],
        clinical.slopes(records, {})["slope_1000ml_per_year"],
        atol=1e-12,
    )


def test_partial_nonfinite_images_rejected_and_full_missing_supported():
    records, banks = sample()
    model = RegularizedFusionPredictor.fit(records, banks, candidate(banks))
    missing = {k: a.copy() for k, a in banks.items()}
    missing["new_dynamic_encoder"][0] = np.nan
    assert model.slopes(records, missing)["clinical_fallback"][0]
    missing["new_dynamic_encoder"][1, 0] = np.inf
    with pytest.raises(ValueError, match="whole-row"):
        model.slopes(records, missing)


def test_projection_fit_width_is_pinned_independently_from_selected_prefix():
    records, banks = sample()
    model = RegularizedFusionPredictor.fit(
        records, banks, candidate(banks), metadata={"projection_fit_components": 16}
    )
    assert (
        model.state["projections"]["new_dynamic_encoder"]["components"].shape[0] == 16
    )
    assert model.candidate["pca_components"] == 4


def test_saved_model_exact_forecast_replay_and_weights_tamper_rejection(tmp_path):
    records, banks = sample()
    model = RegularizedFusionPredictor.fit(records, banks, candidate(banks))
    model.save(tmp_path)
    loaded = RegularizedFusionPredictor.load(tmp_path)
    np.testing.assert_array_equal(
        model.predict(records, banks, [0.3, 0.9])["fvc_ml"],
        loaded.predict(records, banks, [0.3, 0.9])["fvc_ml"],
    )
    with (tmp_path / "model.npz").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        RegularizedFusionPredictor.load(tmp_path)


def test_selection_prefers_clinical_model_within_fold_mean_se():
    candidates = [candidate(["new_dynamic_encoder"]), candidate(alpha=10)]
    candidates[1]["candidate_id"] = "clinical"
    error = np.asarray([[1, 1, 2, 2], [1.6, 1.6, 1.6, 1.6]])
    selection = select_candidate(error, [0, 0, 1, 1], candidates)
    assert selection["minimum_mean_index"] == 0
    assert selection["selected_index"] == 1
    assert selection["best_across_fold_mean_se_ml"] == pytest.approx(0.5)


def test_prespecified_grids_have_expected_counts_and_no_supervised_qwen_bank():
    for name, count in [
        ("regularized_fusion.json", 588),
        ("regularized_fusion_v2.json", 1260),
    ]:
        cfg = json.loads((ROOT / "configs" / name).read_text())
        grid = candidate_grid(cfg)
        assert len(grid) == count
        assert all(
            "qwen" not in bank or bank == "qwen_base_clinical"
            for c in grid
            for bank in c["banks"]
        )


@pytest.mark.parametrize("field", ["baseline_fvc_ml", "baseline_week", "landmark_week"])
def test_nonfinite_baseline_statistics_rejected(field):
    records, _ = sample()
    records[0][field] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        slope_statistics(records)
