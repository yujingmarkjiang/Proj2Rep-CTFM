"""Independent fold-isolation and weighted-kernel regression checks."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from train_regularized_fusion import cross_validate

from lungct.regularized_fusion import (
    RegularizedFusionPredictor,
    batched_solve,
    fit_transforms,
    kernel_components,
    patient_errors,
    select_candidate,
    slope_statistics,
)


def rows(count=12):
    result = []
    for i in range(count):
        baseline = 2700 + 50 * i
        slope = -0.05 - 0.02 * i
        result.append(
            {
                "patient_id": f"patient{i}",
                "task": "fibrosis",
                "split": "train",
                "baseline_age": 55 + i,
                "baseline_sex": "Female" if i % 2 else "Male",
                "baseline_fvc_ml": baseline,
                "baseline_percent": 55 + 2 * i,
                "baseline_smoking_status": "Ex-smoker" if i % 3 else "Never smoked",
                "baseline_week": -4,
                "landmark_week": 0,
                "targets": [
                    {
                        "week": 22,
                        "elapsed_years": 0.5,
                        "fvc_ml": baseline + 500 * slope,
                    },
                    {"week": 48, "elapsed_years": 1, "fvc_ml": baseline + 1000 * slope},
                ],
            }
        )
    return result


def candidate(banks=(), components=2, alpha=3):
    return {
        "banks": list(banks),
        "pca_components": components if banks else 0,
        "clinical_kind": "linear",
        "clinical_scale": 1.0,
        "clinical_alpha": alpha,
        "image_kind": "linear" if banks else "none",
        "image_scale": 1.0,
        "image_alpha": 10.0 if banks else None,
        "candidate_id": str(tuple(banks)),
    }


def banks(count=12, width=10):
    rng = np.random.default_rng(25)
    return {name: rng.normal(size=(count, width)) for name in ["nv_reason", "glint"]}


def test_weighted_dual_equals_direct_penalized_primal_clinical_solution():
    records = rows()
    selected = candidate(alpha=3)
    state = fit_transforms(records, {}, components=1, active_banks=())
    kernel, cross, _ = kernel_components(state, records, {}, [selected])
    weights, response = slope_statistics(records)
    actual, _ = batched_solve(kernel, cross, weights, response, device="cpu")
    design = np.column_stack([state["clinical_train"], np.ones(len(records))])
    expected_coef = np.linalg.solve(
        design.T @ (weights[:, None] * design) + 3 * np.eye(design.shape[1]),
        design.T @ (weights * response),
    )
    np.testing.assert_allclose(actual[0], design @ expected_coef, atol=1e-12)


def test_weighted_target_statistics_preserve_patient_means_and_baseline_clock():
    records = rows(2)
    records[1]["targets"] = records[1]["targets"][:1]
    weight, response = slope_statistics(records)
    np.testing.assert_allclose(weight, [0.625, 0.25])
    np.testing.assert_allclose(response, [-0.05, -0.07])


def test_future_error_metric_is_patient_weighted():
    records = rows(2)
    for target in records[0]["targets"]:
        target["fvc_ml"] = records[0]["baseline_fvc_ml"]
    records[1]["targets"] = [
        {"week": 48, "elapsed_years": 1, "fvc_ml": records[1]["baseline_fvc_ml"] + 1000}
    ]
    errors = patient_errors(records, [0, 0])
    np.testing.assert_array_equal(errors, [[0, 1000]])
    assert errors.mean() == 500


@pytest.mark.parametrize(
    "key,value", [("baseline_week", np.nan), ("landmark_week", np.inf)]
)
def test_nonfinite_clinical_clock_rejected(key, value):
    records = rows(1)
    records[0][key] = value
    with pytest.raises(ValueError, match="finite"):
        slope_statistics(records)


def test_one_se_heuristic_uses_fold_mean_variation_and_can_prefer_no_images():
    clinical = candidate()
    imaging = candidate(["nv_reason"])
    fold_ids = np.repeat(np.arange(5), 2)
    image_errors = np.repeat([80, 100, 120, 100, 100], 2)
    errors = np.vstack([np.full(10, 102), image_errors])
    result = select_candidate(errors, fold_ids, [clinical, imaging])
    assert result["minimum_mean_index"] == 1
    assert result["selected_index"] == 0
    assert result["one_se_threshold_ml"] == pytest.approx(
        100 + np.std([80, 100, 120, 100, 100], ddof=1) / np.sqrt(5)
    )


def test_frozen_prediction_ignores_future_labels_ids_text_and_qwen_fields():
    records, images = rows(), banks()
    predictor = RegularizedFusionPredictor.fit(
        records, images, candidate(["nv_reason", "glint"]), device="cpu"
    )
    original = predictor.predict(records, images, [0, 0.5, 1])
    poisoned = copy.deepcopy(records)
    for row in poisoned:
        row.update(
            patient_id="changed",
            targets=object(),
            label=np.nan,
            prompt="FVC outcome supplied here",
            qwen_logits=object(),
            supervised_parent_features=object(),
            features_path="/not/read.npy",
            nifti_metadata=object(),
            split="test",
        )
    actual = predictor.predict(poisoned, images, [0, 0.5, 1])
    np.testing.assert_array_equal(actual["fvc_ml"], original["fvc_ml"])
    np.testing.assert_array_equal(
        original["fvc_ml"][:, 0], [row["baseline_fvc_ml"] for row in records]
    )


def test_missing_required_bank_uses_exact_independent_clinical_solution():
    records, images = rows(), banks()
    mixed = RegularizedFusionPredictor.fit(
        records, images, candidate(["nv_reason", "glint"]), device="cpu"
    )
    clinical = RegularizedFusionPredictor.fit(records, {}, candidate(), device="cpu")
    missing = {key: value.copy() for key, value in images.items()}
    missing["glint"][2] = np.nan
    output = mixed.slopes(records, missing)
    assert output["clinical_fallback"].tolist() == [False, False, True] + [False] * 9
    assert output["slope_1000ml_per_year"][2] == pytest.approx(
        clinical.slopes(records, {})["slope_1000ml_per_year"][2], abs=1e-12
    )
    good = mixed.slopes(records, images)
    keep = np.arange(12) != 2
    np.testing.assert_array_equal(
        output["slope_1000ml_per_year"][keep], good["slope_1000ml_per_year"][keep]
    )
    missing["glint"][3, 0] = np.nan
    with pytest.raises(ValueError, match="whole-row"):
        mixed.slopes(records, missing)


def test_prefix_PCA_candidate_keeps_identical_fitting_width_for_replay():
    records, images = rows(24), banks(24, 22)
    selected = candidate(["nv_reason"], components=4)
    expected = fit_transforms(
        records, images, components=16, active_banks=["nv_reason"]
    )
    predictor = RegularizedFusionPredictor.fit(
        records,
        images,
        selected,
        device="cpu",
        metadata={"projection_fit_components": 16},
    )
    assert predictor.state["projections"]["nv_reason"]["components"].shape == (16, 22)
    np.testing.assert_array_equal(
        predictor.state["image_train"]["nv_reason"],
        expected["image_train"]["nv_reason"],
    )


def test_heldout_patient_targets_cannot_change_their_fold_predictions(tmp_path):
    records, images = rows(), banks()
    candidates = [candidate(), candidate(["nv_reason", "glint"])]
    config = {"pca_components": [2], "bank_order": ["nv_reason", "glint"]}
    _, original, _, fold_ids = cross_validate(
        records, images, candidates, config, 3, 73, tmp_path / "original", "cpu"
    )
    poisoned = copy.deepcopy(records)
    heldout = np.flatnonzero(fold_ids == 0)
    for i in heldout:
        for target in poisoned[i]["targets"]:
            target["fvc_ml"] += 1000
    _, actual, _, _ = cross_validate(
        poisoned, images, candidates, config, 3, 73, tmp_path / "changed", "cpu"
    )
    np.testing.assert_array_equal(actual[:, heldout], original[:, heldout])


def test_saved_frozen_predictor_replays_and_rejects_state_tamper(tmp_path):
    records, images = rows(), banks()
    predictor = RegularizedFusionPredictor.fit(
        records, images, candidate(["nv_reason", "glint"]), device="cpu"
    )
    predictor.save(tmp_path / "head")
    reloaded = RegularizedFusionPredictor.load(tmp_path / "head")
    np.testing.assert_array_equal(
        predictor.slopes(records, images)["slope_1000ml_per_year"],
        reloaded.slopes(records, images)["slope_1000ml_per_year"],
    )
    with (tmp_path / "head/model.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        RegularizedFusionPredictor.load(tmp_path / "head")
