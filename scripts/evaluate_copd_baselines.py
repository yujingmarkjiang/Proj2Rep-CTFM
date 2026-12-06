#!/usr/bin/env python3
'Fit pre-BD COPD-related controls; temporal test needs a joint-model freeze.'

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from prepare_nhanes_copd import FEATURE_COLUMNS
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = tuple(key for key in FEATURE_COLUMNS if key != "smoking_status")
SMOKING_CATEGORIES = ["current", "former", "never", "unknown"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_records(path: Path, expected_split: str) -> list[dict]:
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not records or len({row["patient_id"] for row in records}) != len(records):
        raise ValueError("Empty records or duplicate patient identifiers")
    for row in records:
        if row["split"] != expected_split or row["task"] != "post_bd_obstruction":
            raise ValueError("Unexpected task or partition")
        if set(row["features"]) != set(FEATURE_COLUMNS) or row["label"] not in (0, 1):
            raise ValueError("Feature allowlist or target mismatch")
        if row["features"]["smoking_status"] not in SMOKING_CATEGORIES:
            raise ValueError("Unrecognized smoking category")
    return records


def feature_frame(records: list[dict]) -> pd.DataFrame:
    """Target, quality, design and provenance fields cannot enter this frame."""
    frame = pd.DataFrame([row["features"] for row in records], columns=FEATURE_COLUMNS)
    for key in NUMERIC_FEATURES:
        frame[key] = pd.to_numeric(frame[key], errors="raise")
        if np.isinf(frame[key].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite predictor: {key}")
    return frame


def metric_set(
    labels, predicted, probability=None, ranking_score=None, weights=None
) -> dict:
    labels = np.asarray(labels, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    weights = (
        np.ones(len(labels), dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    if (
        labels.shape != predicted.shape
        or labels.shape != weights.shape
        or not len(labels)
    ):
        raise ValueError("Metric vectors must be nonempty and aligned")
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Weights must be positive finite values")
    tp = float(weights[(labels == 1) & (predicted == 1)].sum())
    fn = float(weights[(labels == 1) & (predicted == 0)].sum())
    tn = float(weights[(labels == 0) & (predicted == 0)].sum())
    fp = float(weights[(labels == 0) & (predicted == 1)].sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    probability = None if probability is None else np.asarray(probability, dtype=float)
    score = (
        probability if ranking_score is None else np.asarray(ranking_score, dtype=float)
    )
    if probability is not None and (
        probability.shape != labels.shape
        or not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Probabilities must align and lie in [0,1]")
    if score is not None and (
        score.shape != labels.shape or not np.isfinite(score).all()
    ):
        raise ValueError("Ranking scores must be finite and aligned")
    both_classes = len(np.unique(labels)) == 2
    return {
        "patients": len(labels),
        "positive_patients": int(labels.sum()),
        "weighted_prevalence_in_verified_subgroup": float(
            np.average(labels, weights=weights)
        ),
        "auroc": float(roc_auc_score(labels, score, sample_weight=weights))
        if both_classes and score is not None
        else None,
        "auprc": float(average_precision_score(labels, score, sample_weight=weights))
        if both_classes and score is not None
        else None,
        "brier": float(brier_score_loss(labels, probability, sample_weight=weights))
        if probability is not None
        else None,
        "log_loss": float(
            log_loss(labels, probability, sample_weight=weights, labels=[0, 1])
        )
        if probability is not None
        else None,
        "balanced_accuracy": (sensitivity + specificity) / 2 if both_classes else None,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else None,
        "accuracy": (tp + tn) / float(weights.sum()),
        "confusion_weight_sums": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
    }


def preprocessing(ratio_only=False) -> ColumnTransformer:
    numeric = ["pre_fev1_fvc"] if ratio_only else list(NUMERIC_FEATURES)
    transformations = [
        (
            "numeric",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            numeric,
        ),
    ]
    if not ratio_only:
        transformations.append(
            (
                "smoking",
                OneHotEncoder(
                    categories=[SMOKING_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["smoking_status"],
            )
        )
    return ColumnTransformer(
        transformations, remainder="drop", verbose_feature_names_out=True
    )


def candidate_pipeline(kind: str, settings: dict) -> Pipeline:
    if kind in ("ratio_logistic", "clinical_logistic"):
        model = LogisticRegression(
            C=settings["C"], max_iter=2000, solver="lbfgs", random_state=20261114
        )
    elif kind == "clinical_hgb":
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=100,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=20261114,
            **settings,
        )
    else:
        raise ValueError(f"Unknown candidate kind: {kind}")
    return Pipeline(
        [
            ("preprocess", preprocessing(ratio_only=kind == "ratio_logistic")),
            ("model", model),
        ]
    )


def model_grid() -> dict[str, list[dict]]:
    return {
        "ratio_logistic": [{"C": value} for value in (0.01, 0.1, 1.0, 10.0, 100.0)],
        "clinical_logistic": [{"C": value} for value in (0.01, 0.1, 1.0, 10.0, 100.0)],
        "clinical_hgb": [
            {
                "max_leaf_nodes": nodes,
                "max_depth": depth,
                "l2_regularization": regularization,
            }
            for nodes in (3, 7)
            for depth in (2, 3)
            for regularization in (1.0, 10.0)
        ],
    }


def evaluate_records(
    records: list[dict], models: dict[str, Pipeline]
) -> tuple[dict, pd.DataFrame]:
    frame = feature_frame(records)
    labels = np.array([row["label"] for row in records], dtype=int)
    weights = np.array(
        [row["survey"]["mec_weight_2yr"] for row in records], dtype=float
    )
    metrics, predictions = {}, []
    rule_predicted = (frame.pre_fev1_fvc.to_numpy() < 0.70).astype(int)
    entries = [
        ("pre_bd_ratio_rule", None, -frame.pre_fev1_fvc.to_numpy(), rule_predicted)
    ]
    for name, model in models.items():
        probability = model.predict_proba(frame)[:, 1]
        entries.append(
            (name, probability, probability, (probability >= 0.5).astype(int))
        )
    for name, probability, score, predicted in entries:
        metrics[name] = {
            "unweighted": metric_set(labels, predicted, probability, score),
            "mec_weighted": metric_set(labels, predicted, probability, score, weights),
            "decision_rule": "pre_FEV1/FVC <0.70"
            if probability is None
            else "predicted_probability >=0.5",
            "ranking_score": "negative pre_FEV1/FVC"
            if probability is None
            else "predicted probability",
            "probability_metrics_available": probability is not None,
        }
        for index, row in enumerate(records):
            predictions.append(
                {
                    "patient_id": row["patient_id"],
                    "split": row["split"],
                    "model": name,
                    "label": row["label"],
                    "probability": None
                    if probability is None
                    else float(probability[index]),
                    "ranking_score": float(score[index]),
                    "predicted": int(predicted[index]),
                    "mec_weight_2yr": float(weights[index]),
                }
            )
    return metrics, pd.DataFrame(predictions)


def fit_development(
    data_dir: Path, output_dir: Path, checkpoint_dir: Path, threads: int
) -> dict:
    if (output_dir / "test_metrics.json").exists():
        raise ValueError(
            "Test was already evaluated; use a new research version before refitting"
        )
    train_path, validation_path = (
        data_dir / "train.jsonl",
        data_dir / "validation.jsonl",
    )
    train = load_records(train_path, "train")
    validation = load_records(validation_path, "validation")
    train_ids, val_ids = (
        {r["patient_id"] for r in train},
        {r["patient_id"] for r in validation},
    )
    if train_ids & val_ids:
        raise ValueError("Train/validation patients overlap")
    x_train, x_validation = feature_frame(train), feature_frame(validation)
    y_train = np.array([r["label"] for r in train], dtype=int)
    y_validation = np.array([r["label"] for r in validation], dtype=int)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training requires both outcome classes")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    selected, search, artifacts = {}, {}, {}
    with threadpool_limits(limits=threads):
        for kind, grid in model_grid().items():
            best_key, best_model, best_settings = None, None, None
            search[kind] = []
            for index, settings in enumerate(grid):
                model = candidate_pipeline(kind, settings)
                model.fit(x_train, y_train)
                probability = model.predict_proba(x_validation)[:, 1]
                score = float(brier_score_loss(y_validation, probability))
                search[kind].append({"settings": settings, "validation_brier": score})
                key = (score, index)
                if best_key is None or key < best_key:
                    best_key, best_model, best_settings = key, model, settings
            selected[kind] = best_model
            path = checkpoint_dir / f"{kind}.joblib"
            joblib.dump(best_model, path)
            artifacts[kind] = {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "selected_settings": best_settings,
                "validation_brier": best_key[0],
            }
        metrics, predictions = evaluate_records(validation, selected)
    write_json(output_dir / "validation_metrics.json", metrics)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    logistic = selected["clinical_logistic"]
    pd.DataFrame(
        {
            "transformed_feature": logistic.named_steps[
                "preprocess"
            ].get_feature_names_out(),
            "log_odds_coefficient": logistic.named_steps["model"].coef_[0],
        }
    ).to_csv(output_dir / "clinical_logistic_coefficients.csv", index=False)
    write_json(
        output_dir / "fit_audit.json",
        {
            "train_patients": sorted(train_ids),
            "validation_patients": sorted(val_ids),
            "fitting_and_imputation": "training patients only",
            "feature_allowlist": list(FEATURE_COLUMNS),
            "post_bd_target_quality_survey_ids_excluded_from_predictors": True,
            "test_records_loaded": False,
        },
    )
    receipt = {
        "status": "validation_selected_test_not_evaluated",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "script_sha256": sha256(Path(__file__)),
        "clinical_scope": "measured post-BD obstruction in NHANES selected/completed subgroup",
        "not_established": [
            "clinical COPD diagnosis",
            "population screening",
            "longitudinal progression",
            "CT COPD performance",
        ],
        "train": {
            "path": str(train_path.resolve()),
            "sha256": sha256(train_path),
            "patients": len(train),
        },
        "validation": {
            "path": str(validation_path.resolve()),
            "sha256": sha256(validation_path),
            "patients": len(validation),
        },
        "test_records_loaded": False,
        "fitting": "all parameters including preprocessing learned from train only; no train+validation refit",
        "selection": "minimum validation unweighted Brier within each model family; ties use fixed grid order",
        "validation_metrics_caveat": "used for hyperparameter selection; not an unbiased independent estimate",
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": ["smoking_status"],
        "probability_decision_threshold": 0.5,
        "fixed_rule": {
            "input": "pre_fev1_fvc",
            "operator": "<",
            "threshold": 0.70,
            "probability": None,
        },
        "models": artifacts,
        "search": search,
        "survey_weight_caveat": "MEC-weighted descriptive sensitivity analysis within verified subgroup; not population prevalence or design-correct uncertainty",
    }
    write_json(output_dir / "selection.json", receipt)
    return receipt


def evaluate_locked_test(
    data_dir: Path, output_dir: Path, joint_lock: Path, threads: int
) -> dict:
    selection_path = output_dir / "selection.json"
    lock = json.loads(joint_lock.read_text())
    if lock.get("status") != "locked_before_test" or lock.get(
        "copd_baseline_selection_sha256"
    ) != sha256(selection_path):
        raise ValueError(
            "Joint lock must predeclare the exact frozen baseline selection hash"
        )
    if (output_dir / "test_metrics.json").exists():
        raise ValueError(
            "Test metrics already exist; refusing repeated test evaluation"
        )
    receipt = json.loads(selection_path.read_text())
    if receipt["status"] != "validation_selected_test_not_evaluated":
        raise ValueError("Unexpected baseline selection status")
    models = {}
    for kind, artifact in receipt["models"].items():
        path = Path(artifact["path"])
        if sha256(path) != artifact["sha256"]:
            raise ValueError("Frozen model hash mismatch")
        models[kind] = joblib.load(path)
    test_path = data_dir / "test.jsonl"
    test = load_records(test_path, "test")
    audit = json.loads((output_dir / "fit_audit.json").read_text())
    if {r["patient_id"] for r in test} & set(
        audit["train_patients"] + audit["validation_patients"]
    ):
        raise ValueError("Test participants overlap development")
    with threadpool_limits(limits=threads):
        metrics, predictions = evaluate_records(test, models)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    write_json(output_dir / "test_metrics.json", metrics)
    result = {
        "status": "frozen_baselines_evaluated_once_on_temporal_test",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "joint_lock_path": str(joint_lock.resolve()),
        "joint_lock_sha256": sha256(joint_lock),
        "baseline_selection_sha256": sha256(selection_path),
        "test_source_sha256": sha256(test_path),
        "patients": len(test),
        "refit": False,
        "threshold_changed": False,
        "scope": receipt["clinical_scope"],
        "limitations": receipt["not_established"],
    }
    write_json(output_dir / "test_evaluation_receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data/processed/nhanes_copd"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/shared_lung_v1/copd_baselines",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints/shared_lung_v1/copd_baselines",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--joint-lock", type=Path)
    args = parser.parse_args()
    if args.evaluate_test:
        if args.joint_lock is None:
            parser.error("--evaluate-test requires --joint-lock")
        result = evaluate_locked_test(
            args.data_dir, args.output_dir, args.joint_lock, args.threads
        )
    else:
        if args.joint_lock is not None:
            parser.error("--joint-lock is only used with --evaluate-test")
        result = fit_development(
            args.data_dir, args.output_dir, args.checkpoint_dir, args.threads
        )
    print(
        json.dumps(
            {"status": result["status"], "output_dir": str(args.output_dir)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
