"""Control-model leakage checks and the one-pass temporal test boundary."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_copd_baselines as baseline
from prepare_nhanes_copd import CYCLES, make_record


def record(index, split="train"):
    row = {
        "SEQN": 10000 + index,
        "RIDAGEYR": 40 + index % 30,
        "RIAGENDR": 1 + index % 2,
        "SPXNSTAT": 1,
        "SPXBSTAT": 1,
        "SPDBRONC": 1,
        "SPXNFVC": 3000,
        "SPXNFEV1": 1500 + index % 3 * 300,
        "SPXNPEF": 5000,
        "SPXNF257": 1000,
        "SPXNQFVC": "A",
        "SPXNQFV1": "A",
        "SPXBFVC": 3000,
        "SPXBFEV1": 1800 + index % 2 * 600,
        "SPXBQFVC": "A",
        "SPXBQFV1": "A",
        "SMQ020": 2,
        "BMXHT": 160 + index % 10,
        "BMXBMI": 20 + index % 10,
        "WTMEC2YR": 1000 + index,
    }
    cycle = next(c for c in CYCLES if c["split"] == split)
    return make_record(row, cycle)


def write_records(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_post_target_changes_cannot_change_predictor_frame():
    first = record(1)
    altered = deepcopy(first)
    altered["target"] = {"post_fev1_fvc": 0.1}
    altered["label"] = 1 - first["label"]
    altered["quality"]["post_fvc"] = "B"
    assert baseline.feature_frame([first]).equals(baseline.feature_frame([altered]))
    assert "mec_weight_2yr" not in baseline.feature_frame([first])


def test_fixed_rule_has_no_invented_probabilities_and_metrics_use_threshold():
    rows = [record(i, "validation") for i in range(6)]
    metrics, predictions = baseline.evaluate_records(rows, {})
    result = metrics["pre_bd_ratio_rule"]
    assert result["unweighted"]["brier"] is None
    assert result["unweighted"]["log_loss"] is None
    assert predictions.probability.isna().all()
    expected = [int(row["features"]["pre_fev1_fvc"] < 0.7) for row in rows]
    assert predictions.predicted.tolist() == expected


def test_probability_and_weighted_classification_metrics_are_correct():
    result = baseline.metric_set([1, 1, 0, 0], [1, 0, 0, 1], [0.9, 0.3, 0.2, 0.8])
    assert result["sensitivity"] == 0.5 and result["specificity"] == 0.5
    assert result["brier"] == pytest.approx(np.mean([0.01, 0.49, 0.04, 0.64]))
    weighted = baseline.metric_set([1, 1, 0, 0], [1, 0, 0, 1], weights=[3, 1, 2, 2])
    assert weighted["sensitivity"] == 0.75
    assert weighted["specificity"] == 0.5
    assert weighted["balanced_accuracy"] == 0.625


def test_training_imputation_is_unchanged_by_validation_values():
    train = baseline.feature_frame([record(i) for i in range(30)])
    train.loc[0, "height_cm"] = np.nan
    model = baseline.candidate_pipeline("clinical_logistic", {"C": 1})
    model.fit(train, np.array([i % 2 for i in range(30)]))
    imputer = (
        model.named_steps["preprocess"]
        .named_transformers_["numeric"]
        .named_steps["impute"]
    )
    expected = float(train.height_cm.median())
    index = baseline.NUMERIC_FEATURES.index("height_cm")
    assert imputer.statistics_[index] == expected
    validation = baseline.feature_frame([record(i, "validation") for i in range(5)])
    validation.height_cm = 99999
    model.predict_proba(validation)
    assert imputer.statistics_[index] == expected


def test_development_can_run_without_any_test_file_and_lock_guards_test(
    tmp_path, monkeypatch
):
    data = tmp_path / "data"
    output, checkpoints = tmp_path / "results", tmp_path / "checkpoints"
    data.mkdir()
    write_records(data / "train.jsonl", [record(i) for i in range(30)])
    write_records(
        data / "validation.jsonl", [record(i, "validation") for i in range(10)]
    )
    monkeypatch.setattr(
        baseline,
        "model_grid",
        lambda: {
            "ratio_logistic": [{"C": 1.0}],
            "clinical_logistic": [{"C": 1.0}],
            "clinical_hgb": [
                {"max_leaf_nodes": 3, "max_depth": 2, "l2_regularization": 1.0}
            ],
        },
    )
    receipt = baseline.fit_development(data, output, checkpoints, 1)
    assert receipt["test_records_loaded"] is False
    assert not (data / "test.jsonl").exists()
    assert all(Path(item["path"]).exists() for item in receipt["models"].values())
    lock = tmp_path / "lock.json"
    baseline.write_json(
        lock,
        {"status": "locked_before_test", "copd_baseline_selection_sha256": "wrong"},
    )
    with pytest.raises(ValueError, match="exact frozen"):
        baseline.evaluate_locked_test(data, output, lock, 1)
    write_records(data / "test.jsonl", [record(i, "test") for i in range(8)])
    baseline.write_json(
        lock,
        {
            "status": "locked_before_test",
            "copd_baseline_selection_sha256": baseline.sha256(
                output / "selection.json"
            ),
        },
    )
    result = baseline.evaluate_locked_test(data, output, lock, 1)
    assert result["refit"] is False
    assert result["patients"] == 8
    with pytest.raises(ValueError, match="already exist"):
        baseline.evaluate_locked_test(data, output, lock, 1)
    with pytest.raises(ValueError, match="already evaluated"):
        baseline.fit_development(data, output, checkpoints, 1)


def test_unexpected_predictors_and_overlapping_ids_are_rejected(tmp_path):
    row = record(1)
    row["features"]["post_fev1_fvc"] = 0.4
    path = tmp_path / "train.jsonl"
    write_records(path, [row])
    with pytest.raises(ValueError, match="allowlist"):
        baseline.load_records(path, "train")
    write_records(path, [record(1), record(1)])
    with pytest.raises(ValueError, match="duplicate"):
        baseline.load_records(path, "train")
