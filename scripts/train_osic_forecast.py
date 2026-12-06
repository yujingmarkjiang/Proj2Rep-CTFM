#!/usr/bin/env python3
"""Patient-separated OSIC FVC pilot: frozen CT-FM, small regression heads."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.forecast import (
    SlopeHead,
    build_landmark_rows,
    forecast_fvc,
    forecast_metrics,
    patient_weighted_mse,
)

CLINICAL_NAMES = [
    "baseline_fvc_l",
    "baseline_percent_fraction",
    "age_centuries",
    "baseline_week_years",
    "ct_age_at_landmark_years",
    "female",
    "ex_smoker",
    "current_smoker",
    "never_smoker",
]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def clinical_vector(record):
    sex, smoking = record["baseline_sex"], record["baseline_smoking_status"]
    if sex not in ("Male", "Female") or smoking not in (
        "Ex-smoker",
        "Currently smokes",
        "Never smoked",
    ):
        raise ValueError("Unexpected baseline categorical value")
    return [
        record["baseline_fvc_ml"] / 1000,
        record["baseline_percent"] / 100,
        record["baseline_age"] / 100,
        record["baseline_week"] / 52,
        record["landmark_week"] / 52,
        float(sex == "Female"),
        float(smoking == "Ex-smoker"),
        float(smoking == "Currently smokes"),
        float(smoking == "Never smoked"),
    ]


def patient_split(records, seed):
    if len(records) < 30:
        raise ValueError(
            "Too few imaging/clinical eligible patients for the locked three-way pilot"
        )
    ordered = sorted(
        [r["patient_id"] for r in records],
        key=lambda patient: hashlib.sha256(f"{seed}:{patient}".encode()).hexdigest(),
    )
    held = round(len(ordered) * 0.2)
    split = {
        patient: ("test" if i < held else "validation" if i < 2 * held else "train")
        for i, patient in enumerate(ordered)
    }
    return split


def visits(records):
    patient_index, target, weeks, baseline, baseline_weeks, ids, landmarks = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i, record in enumerate(records):
        for row in record["targets"]:
            if row["week"] <= record["landmark_week"]:
                raise ValueError(
                    "A target is available at/before its prediction landmark"
                )
            patient_index.append(i)
            target.append(row["fvc_ml"])
            weeks.append(row["week"])
            baseline.append(record["baseline_fvc_ml"])
            baseline_weeks.append(record["baseline_week"])
            ids.append(record["patient_id"])
            landmarks.append(record["landmark_week"])
    result = {
        "patient_index": np.asarray(patient_index, dtype=np.int64),
        "target": np.asarray(target, dtype=np.float64),
        "weeks": np.asarray(weeks),
        "baseline": np.asarray(baseline),
        "baseline_weeks": np.asarray(baseline_weeks),
        "patient_ids": np.asarray(ids),
        "landmarks": np.asarray(landmarks),
    }
    result["years"] = (result["weeks"] - result["baseline_weeks"]) / 52
    counts = np.bincount(result["patient_index"], minlength=len(records))
    result["weights"] = 1 / counts[result["patient_index"]]
    return result


def predict_slopes(slopes, data):
    return data["baseline"] + data["years"] * 1000 * slopes[data["patient_index"]]


def score(prediction, data):
    return forecast_metrics(prediction, data["target"], data["patient_ids"])


def ridge_fit(features, records, alpha):
    data = visits(records)
    augmented = np.column_stack([features, np.ones(len(features))])
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(
        augmented[data["patient_index"]] * data["years"][:, None],
        (data["target"] - data["baseline"]) / 1000,
        sample_weight=data["weights"],
    )
    return model


def ridge_slopes(model, features):
    return model.predict(np.column_stack([features, np.ones(len(features))]))


def bootstrap_difference(prediction_a, prediction_b, data, seed, samples):
    ids = sorted(set(data["patient_ids"]))
    differences = np.asarray(
        [
            np.abs(
                prediction_a[data["patient_ids"] == patient]
                - data["target"][data["patient_ids"] == patient]
            ).mean()
            - np.abs(
                prediction_b[data["patient_ids"] == patient]
                - data["target"][data["patient_ids"] == patient]
            ).mean()
            for patient in ids
        ]
    )
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(samples, len(ids)), replace=True).mean(1)
    return {
        "mean_paired_patient_mae_difference_ml": float(differences.mean()),
        "ci95_ml": np.quantile(draws, [0.025, 0.975]).tolist(),
        "patients": len(ids),
        "resamples": samples,
        "direction": "negative favors first model; patients are the bootstrap unit",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-manifest",
        type=Path,
        default=ROOT / "results/osic_features_20261114/manifest.json",
    )
    parser.add_argument(
        "--run-dir", type=Path, default=ROOT / "results/osic_forecast_20261114"
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/osic_fvc_pilot.json"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.run_dir.exists():
        raise FileExistsError(
            "Use a new run directory; completed holdout results cannot be overwritten"
        )
    cfg = json.loads(args.config.read_text())
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    features_receipt = json.loads(args.features_manifest.read_text())
    if (
        not features_receipt["encoder_parameters_and_buffers_unchanged"]
        or features_receipt["encoder_trainable_parameters"] != 0
    ):
        raise ValueError("Feature generation did not preserve the frozen encoder")
    source_csv = ROOT / "data/raw/public/osic_fibrosis/train.csv"
    clinical, clinical_exclusions = build_landmark_rows(pd.read_csv(source_csv))
    feature_map = {r["patient_id"]: r for r in features_receipt["records"]}
    if len(feature_map) != len(features_receipt["records"]):
        raise ValueError("Duplicate feature patient")
    records = sorted(
        [r for r in clinical if r["patient_id"] in feature_map],
        key=lambda r: r["patient_id"],
    )
    features = []
    for record in records:
        row = feature_map[record["patient_id"]]
        path = (ROOT / row["features_path"]).resolve()
        if not path.is_relative_to((ROOT / "data/processed/osic_fvc").resolve()):
            raise ValueError("Features outside audited OSIC cache")
        if sha(path) != row["features_sha256"]:
            raise ValueError("CT feature hash mismatch")
        array = np.load(path, allow_pickle=False).reshape(-1)
        if array.shape != (512,) or not np.isfinite(array).all():
            raise ValueError("Invalid CT features")
        features.append(array)
    features = np.stack(features).astype(np.float64)
    covariates = np.asarray([clinical_vector(r) for r in records])
    split = patient_split(records, seed)
    partitions = {
        name: np.asarray(
            [i for i, r in enumerate(records) if split[r["patient_id"]] == name]
        )
        for name in ["train", "validation", "test"]
    }
    args.run_dir.mkdir(parents=True)
    cfg.update(
        created_utc=datetime.now(UTC).isoformat(),
        source_csv_sha256=sha(source_csv),
        feature_manifest_sha256=sha(args.features_manifest),
        script_sha256=sha(__file__),
        forecast_component_sha256=sha(ROOT / "src/lungct/forecast.py"),
        source_config_sha256=sha(args.config),
        encoder_trainable_parameters=0,
        source_quality_receipt="results/osic_download/source_quality.json",
        clinical_feature_names=CLINICAL_NAMES,
    )
    save_json(args.run_dir / "locked_config.json", cfg)
    save_json(
        args.run_dir / "cohort.json",
        {
            "records": records,
            "patient_split": split,
            "clinical_exclusions": clinical_exclusions,
            "imaging_exclusions": features_receipt["exclusions"],
            "patients": {s: len(idx) for s, idx in partitions.items()},
            "targets": {
                s: sum(len(records[i]["targets"]) for i in idx)
                for s, idx in partitions.items()
            },
            "competition_demo_test_used": False,
        },
    )
    
    training = partitions["train"]
    clinical_scaler = StandardScaler().fit(covariates[training])
    ct_scaler = StandardScaler().fit(features[training])
    pca = PCA(
        n_components=min(cfg["ct_pca_components"], len(training) - 1), svd_solver="full"
    )
    pca.fit(ct_scaler.transform(features[training]))
    clinical_x = clinical_scaler.transform(covariates)
    fused_x = np.column_stack(
        [clinical_x, pca.transform(ct_scaler.transform(features))]
    )
    np.savez(
        args.run_dir / "preprocessing.npz",
        clinical_mean=clinical_scaler.mean_,
        clinical_scale=clinical_scaler.scale_,
        ct_mean=ct_scaler.mean_,
        ct_scale=ct_scaler.scale_,
        pca_mean=pca.mean_,
        pca_components=pca.components_,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
    groups = {s: [records[i] for i in idx] for s, idx in partitions.items()}
    visit_data = {s: visits(groups[s]) for s in groups}
    selected_ridge, ridge_search = {}, {}
    for name, matrix in [
        ("clinical_ridge", clinical_x),
        ("ct_clinical_ridge", fused_x),
    ]:
        candidates = []
        for alpha in cfg["ridge_alphas"]:
            model = ridge_fit(matrix[training], groups["train"], alpha)
            predictions = predict_slopes(
                ridge_slopes(model, matrix[partitions["validation"]]),
                visit_data["validation"],
            )
            candidates.append(
                (score(predictions, visit_data["validation"])["mae_ml"], alpha, model)
            )
        best = min(candidates, key=lambda x: (x[0], x[1]))
        selected_ridge[name] = best[2]
        ridge_search[name] = {
            "selected_alpha": best[1],
            "validation_mae_ml": best[0],
            "candidates": [
                {"alpha": a, "validation_mae_ml": m} for m, a, _ in candidates
            ],
        }
    save_json(args.run_dir / "ridge_validation.json", ridge_search)
    np.savez(
        args.run_dir / "ridge_heads.npz",
        **{name: model.coef_ for name, model in selected_ridge.items()},
    )
    device = torch.device(args.device)
    head = SlopeHead(fused_x.shape[1], hidden=cfg["mlp_hidden"]).to(device)
    trainable = list(head.parameters())
    initial = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.AdamW(
        trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    train_x = torch.tensor(fused_x[training], dtype=torch.float32, device=device)
    train_data = visit_data["train"]
    indices = torch.tensor(train_data["patient_index"], device=device)
    target = torch.tensor(train_data["target"], dtype=torch.float32, device=device)
    baseline = torch.tensor(train_data["baseline"], dtype=torch.float32, device=device)
    baseline_week = torch.tensor(
        train_data["baseline_weeks"], dtype=torch.float32, device=device
    )
    target_week = torch.tensor(train_data["weeks"], dtype=torch.float32, device=device)
    validation_x = torch.tensor(
        fused_x[partitions["validation"]], dtype=torch.float32, device=device
    )
    best_mae, best_step, best_state = float("inf"), None, None
    log, start = [], time.monotonic()
    for step in range(1, cfg["max_steps"] + 1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        slopes = head(train_x)
        prediction = forecast_fvc(slopes[indices], baseline, baseline_week, target_week)
        loss = patient_weighted_mse(prediction / 1000, target / 1000, indices)
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite forecasting loss")
        loss.backward()
        if not all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in trainable
        ):
            raise ValueError("Missing or nonfinite head gradients")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable, 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        if step == 1 or step % cfg["validation_every"] == 0:
            head.eval()
            with torch.inference_mode():
                validation_slopes = head(validation_x).cpu().numpy()
                current_train_slopes = head(train_x).cpu().numpy()
            validation_metrics = score(
                predict_slopes(validation_slopes, visit_data["validation"]),
                visit_data["validation"],
            )
            item = {
                "step": step,
                "loss": float(loss.item()),
                "gradient_norm": float(gradient_norm.item()),
                "train_mae_ml": score(
                    predict_slopes(current_train_slopes, train_data), train_data
                )["mae_ml"],
                "validation_mae_ml": validation_metrics["mae_ml"],
                "finite_gradients": True,
                "elapsed_seconds": time.monotonic() - start,
            }
            log.append(item)
            print(json.dumps(dict(event="training_progress", **item)), flush=True)
            if item["validation_mae_ml"] < best_mae:
                best_mae, best_step = item["validation_mae_ml"], step
                best_state = copy.deepcopy(head.state_dict())
            save_json(args.run_dir / "training_log.json", log)
            if step - best_step >= cfg["early_stopping_steps"]:
                break
    if best_state is None:
        raise ValueError("No valid head checkpoint selected")
    head.load_state_dict(best_state)
    head.eval()
    if not all(torch.isfinite(p).all().item() for p in head.parameters()):
        raise ValueError("Nonfinite selected head")
    changed = sum(
        not torch.equal(before, p.detach())
        for before, p in zip(initial, trainable, strict=True)
    )
    if changed == 0:
        raise ValueError("No head parameter updated")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()},
        args.run_dir / "best_head.safetensors",
    )
    
    validation_choices = {
        "persistence": score(
            visit_data["validation"]["baseline"], visit_data["validation"]
        )["mae_ml"],
        **{name: item["validation_mae_ml"] for name, item in ridge_search.items()},
        "ct_clinical_mlp": best_mae,
    }
    selected_name = min(validation_choices, key=validation_choices.get)
    save_json(
        args.run_dir / "selection_locked_before_test.json",
        {
            "best_mlp_step": best_step,
            "selected_model": selected_name,
            "validation_mae_ml": validation_choices,
            "test_evaluated": False,
            "best_head_sha256": sha(args.run_dir / "best_head.safetensors"),
        },
    )
    evaluations, all_predictions = {}, []
    for split_name in ["train", "validation", "test"]:
        idx, data = partitions[split_name], visit_data[split_name]
        with torch.inference_mode():
            mlp_slopes = (
                head(torch.tensor(fused_x[idx], dtype=torch.float32, device=device))
                .cpu()
                .numpy()
            )
        predictions = {
            "persistence": data["baseline"],
            "clinical_ridge": predict_slopes(
                ridge_slopes(selected_ridge["clinical_ridge"], clinical_x[idx]), data
            ),
            "ct_clinical_ridge": predict_slopes(
                ridge_slopes(selected_ridge["ct_clinical_ridge"], fused_x[idx]), data
            ),
            "ct_clinical_mlp": predict_slopes(mlp_slopes, data),
        }
        evaluations[split_name] = {
            name: score(pred, data) for name, pred in predictions.items()
        }
        if split_name == "test":
            paired = {
                f"{first}_minus_{second}": bootstrap_difference(
                    predictions[first],
                    predictions[second],
                    data,
                    seed,
                    cfg["bootstrap_patient_resamples"],
                )
                for first, second in [
                    ("ct_clinical_ridge", "clinical_ridge"),
                    ("ct_clinical_mlp", "clinical_ridge"),
                ]
            }
            low, high = cfg["secondary_forecast_interval_weeks"]
            masks = {
                "forecast_interval_26_52_weeks": (
                    (data["weeks"] - data["landmarks"]) >= low
                )
                & ((data["weeks"] - data["landmarks"]) <= high),
                "ct_age_at_landmark_le26_weeks": data["landmarks"]
                <= cfg["sensitivity_ct_lag_max_weeks"],
            }
            secondary = {}
            for label, mask in masks.items():
                secondary[label] = (
                    {
                        name: forecast_metrics(
                            pred[mask], data["target"][mask], data["patient_ids"][mask]
                        )
                        for name, pred in predictions.items()
                    }
                    if mask.any()
                    else {"status": "no_eligible_test_observations"}
                )
        for j in range(len(data["target"])):
            all_predictions.append(
                dict(
                    split=split_name,
                    patient_id=str(data["patient_ids"][j]),
                    week=float(data["weeks"][j]),
                    landmark_week=float(data["landmarks"][j]),
                    baseline_week=float(data["baseline_weeks"][j]),
                    observed_fvc_ml=float(data["target"][j]),
                    **{name: float(pred[j]) for name, pred in predictions.items()},
                )
            )
    pd.DataFrame(all_predictions).to_csv(args.run_dir / "predictions.csv", index=False)
    save_json(args.run_dir / "metrics.json", evaluations)
    save_json(args.run_dir / "paired_test_uncertainty.json", paired)
    save_json(args.run_dir / "secondary_test_metrics.json", secondary)
    unchanged = all(
        sha(ROOT / row["features_path"]) == row["features_sha256"]
        for row in features_receipt["records"]
    )
    if not unchanged:
        raise ValueError("Frozen CT feature files changed")
    summary = {
        "status": "completed_research_forecasting_pilot",
        "created_utc": datetime.now(UTC).isoformat(),
        "patients": {s: len(idx) for s, idx in partitions.items()},
        "future_observations": {
            s: len(data["target"]) for s, data in visit_data.items()
        },
        "trainable_parameters": sum(p.numel() for p in trainable),
        "changed_head_tensors": changed,
        "optimizer_steps": step,
        "best_step": best_step,
        "selected_model_by_validation": selected_name,
        "encoder_trainable_parameters": 0,
        "frozen_features_unchanged": True,
        "encoder_parameters_and_buffers_unchanged": True,
        "finite_gradients_all_updates": True,
        "clinical_validation": False,
        "test_evaluated_after_selection": True,
        "competition_demo_test_used": False,
        "test_metrics": {
            name: {k: item[k] for k in ["mae_ml", "rmse_ml"]}
            for name, item in evaluations["test"].items()
        },
        "checkpoint": "best_head.safetensors",
        "checkpoint_sha256": sha(args.run_dir / "best_head.safetensors"),
        "feature_manifest_sha256": sha(args.features_manifest),
        "study_config": cfg,
        "device": str(device),
        "training_seconds": time.monotonic() - start,
    }
    save_json(args.run_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
