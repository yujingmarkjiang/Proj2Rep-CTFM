#!/usr/bin/env python3
"""Fit monitoring variation on fitting-patient OOF priors, then replay updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.regularized_fusion import RegularizedFusionPredictor
from lungct.sequential_monitor import fit_monitor


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def records(path, split, expected):
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    rows = [r for r in rows if r["task"] == "fibrosis"]
    if len(rows) != expected or any(r["split"] != split for r in rows):
        raise ValueError("Unexpected fitting/development partition")
    if len({r["patient_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate patient identity")
    return rows


def predict_priors(checkpoint, rows):
    predictor = RegularizedFusionPredictor.load(checkpoint)
    banks = {}
    for bank in predictor.candidate["banks"]:
        source = predictor.metadata["source_receipts"][bank]
        path = ROOT / source["manifest_path"]
        if sha(path) != source["manifest_sha256"]:
            raise ValueError("Prior frozen feature manifest changed")
        manifest = json.loads(path.read_text())
        indexed = {r["patient_id"]: r for r in manifest["records"]}
        arrays = []
        for row in rows:
            entry = indexed[row["patient_id"]]
            path = ROOT / entry["features_path"]
            if sha(path) != entry.get("features_sha256", entry.get("feature_sha256")):
                raise ValueError("Prior image/text array checksum changed")
            arrays.append(np.load(path, allow_pickle=False))
        banks[bank] = np.stack(arrays)
    return predictor.slopes(rows, banks)["slope_1000ml_per_year"]


def replay_cases(rows, updates, target_start=None):
    """One case per eligible patient; identical targets for every comparison."""
    target_start = updates if target_start is None else target_start
    if updates < 0 or target_start < updates:
        raise ValueError("Future targets must start after all available updates")
    cases = []
    for row in rows:
        ordered = sorted(row["targets"], key=lambda r: r["week"])
        if len(ordered) <= target_start:
            continue
        history = [
            {"week": t["week"], "fvc_ml": t["fvc_ml"]} for t in ordered[:updates]
        ]
        targets = ordered[target_start:]
        assessment = history[-1]["week"] if history else row["landmark_week"]
        if any(t["week"] <= assessment for t in targets):
            raise ValueError(
                "Replay target must strictly follow the current assessment"
            )
        cases.append(
            {
                "record": row,
                "history": history,
                "targets": targets,
                "assessment": assessment,
            }
        )
    return cases


def evaluate(rows, prior_slopes, monitor, updates, target_start=None):
    methods = {
        name: []
        for name in [
            "static_clinical",
            "static_fusion",
            "recent_fvc",
            "recent_two_slope",
            "updated_clinical",
            "updated_fusion",
        ]
    }
    for case in replay_cases(rows, updates, target_start):
        row, history, targets, assessment = (
            case[k] for k in ["record", "history", "targets", "assessment"]
        )
        pid = row["patient_id"]
        weeks = np.asarray([t["week"] for t in targets], float)
        truth = np.asarray([t["fvc_ml"] for t in targets], float)
        times = (weeks - row["baseline_week"]) / 52
        past = [
            {"week": row["baseline_week"], "fvc_ml": row["baseline_fvc_ml"]},
            *history,
        ]
        latest = past[-1]
        extrapolated = np.full(len(weeks), latest["fvc_ml"], float)
        if len(past) > 1:
            previous = past[-2]
            extrapolated += (
                (weeks - latest["week"])
                * (latest["fvc_ml"] - previous["fvc_ml"])
                / (latest["week"] - previous["week"])
            )
        predictions = {
            "recent_fvc": np.full(len(weeks), latest["fvc_ml"], float),
            "recent_two_slope": extrapolated,
        }
        bands = {}
        for kind in ["clinical", "fusion"]:
            slope = prior_slopes[kind][pid]
            predictions[f"static_{kind}"] = (
                row["baseline_fvc_ml"] + 1000 * slope * times
            )
            posterior = monitor.predict(row, slope, history, weeks, assessment)
            predictions[f"updated_{kind}"] = np.asarray(posterior["mean_fvc_ml"])
            bands[f"updated_{kind}"] = posterior
        for method, predicted in predictions.items():
            error = predicted - truth
            result = {
                "patient_id": pid,
                "updates": updates,
                "assessment_week": assessment,
                "visits": len(targets),
                "mae_ml": float(np.abs(error).mean()),
                "mse_ml2": float(np.square(error).mean()),
                "bias_ml": float(error.mean()),
                "forecast_weeks": weeks.tolist(),
                "predicted_fvc_ml": predicted.tolist(),
                "observed_fvc_ml": truth.tolist(),
            }
            if method in bands:
                band = bands[method]
                covered = (truth >= band["model_based_lower_90_ml"]) & (
                    truth <= band["model_based_upper_90_ml"]
                )
                result.update(
                    model_based_visit_coverage=float(covered.mean()),
                    model_based_trajectory_covered=bool(covered.all()),
                    mean_band_width_ml=float(
                        np.mean(
                            np.asarray(band["model_based_upper_90_ml"])
                            - band["model_based_lower_90_ml"]
                        )
                    ),
                )
            methods[method].append(result)
    metrics = {}
    for method, patients in methods.items():
        metrics[method] = {
            "patients": len(patients),
            "visits": sum(p["visits"] for p in patients),
            "patient_weighted_mae_ml": float(np.mean([p["mae_ml"] for p in patients])),
            "patient_weighted_rmse_ml": float(
                np.sqrt(np.mean([p["mse_ml2"] for p in patients]))
            ),
        }
        if method.startswith("updated"):
            metrics[method].update(
                model_based_patient_mean_visit_coverage=float(
                    np.mean([p["model_based_visit_coverage"] for p in patients])
                ),
                model_based_trajectory_coverage=float(
                    np.mean([p["model_based_trajectory_covered"] for p in patients])
                ),
                mean_band_width_ml=float(
                    np.mean([p["mean_band_width_ml"] for p in patients])
                ),
            )
    return {
        "metrics": metrics,
        "patient_predictions": methods,
        "comparisons_use_identical_patients_and_targets": True,
        "recent_two_slope_with_zero_updates": "Baseline persistence: a second measured point is unavailable",
        "updates": updates,
        "forecast_target_start_index": updates
        if target_start is None
        else target_start,
        "excluded_for_too_few_future_visits": len(rows)
        - len(next(iter(methods.values()))),
    }


def paired_difference(patients, reference, draws, seed):
    by_id = {r["patient_id"]: r["mae_ml"] for r in reference}
    differences = np.asarray([r["mae_ml"] - by_id[r["patient_id"]] for r in patients])
    rng = np.random.default_rng(seed)
    means = differences[
        rng.integers(0, len(differences), size=(draws, len(differences)))
    ].mean(1)
    return {
        "MAE_difference_ml": float(differences.mean()),
        "paired_patient_CI95_ml": np.quantile(means, [0.025, 0.975]).tolist(),
        "patients": len(differences),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/sequential_monitor.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(4)
    output, checkpoint = ROOT / cfg["output_dir"], ROOT / cfg["checkpoint_dir"]
    if output.exists() or checkpoint.exists():
        raise FileExistsError("Choose fresh monitoring output/checkpoint paths")
    output.mkdir(parents=True)
    write(
        output / "protocol_lock.json",
        {
            "config": cfg,
            "config_sha256": sha(args.config),
            "script_sha256": sha(__file__),
            "model_source_sha256": sha(ROOT / "src/lungct/sequential_monitor.py"),
        },
    )
    train = records(ROOT / cfg["training_manifest"], "train", 65)
    oof = json.loads((ROOT / cfg["training_prior_oof"]).read_text())
    by_id = {
        r["patient_id"]: r["slope_1000ml_per_year"] for r in oof["patient_predictions"]
    }
    if set(by_id) != {r["patient_id"] for r in train}:
        raise ValueError("Training OOF prior identities disagree")
    fold_values = oof["outer_fold_by_patient"]
    if isinstance(fold_values, list):
        if len(fold_values) != len(oof["patient_predictions"]):
            raise ValueError("OOF fold assignments and patient rows disagree")
        fold_by_id = {
            row["patient_id"]: fold
            for row, fold in zip(oof["patient_predictions"], fold_values, strict=True)
        }
    else:
        fold_by_id = fold_values
    for row in train:
        pid = row["patient_id"]
        fold = fold_by_id[pid]
        meta = json.loads(
            (
                ROOT
                / cfg["training_prior_outer_checkpoints"]
                / f"fold_{fold}"
                / "model_config.json"
            ).read_text()
        )["metadata"]
        if (
            pid in meta["training_patient_ids"]
            or pid not in meta["held_out_patient_ids"]
        ):
            raise ValueError(
                "Monitoring residual prior must exclude this patient's outcomes"
            )
    monitor, fit = fit_monitor(
        train, [by_id[r["patient_id"]] for r in train], cfg["noise_grid"], cfg["device"]
    )
    provenance = {
        "training_manifest_sha256": sha(ROOT / cfg["training_manifest"]),
        "training_prior_oof_sha256": sha(ROOT / cfg["training_prior_oof"]),
        "prior_patient_fold_exclusion_verified": True,
        "fitting_patients": 65,
        "selection": cfg["selection"],
    }
    monitor.save(checkpoint, provenance)
    write(output / "training_fit.json", fit)
    locked = {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}
    write(
        output / "selection_locked_before_validation.json",
        {
            "fit": fit["selected_parameters"],
            "checkpoint_sha256": locked,
            "validation_outcomes_opened": False,
        },
    )
    validation = records(ROOT / cfg["validation_manifest"], "validation", 29)
    if {r["patient_id"] for r in train} & {r["patient_id"] for r in validation}:
        raise ValueError("Fitting and validation patients overlap")
    priors = {
        kind: dict(
            zip(
                [r["patient_id"] for r in validation],
                predict_priors(ROOT / cfg[f"{kind}_prior_checkpoint"], validation),
                strict=True,
            )
        )
        for kind in ["clinical", "fusion"]
    }
    results = {
        f"matched_updates_{count}": evaluate(
            validation, priors, monitor, count, target_start=2
        )
        for count in [0, 1, 2]
    }
    results["baseline_all_future"] = evaluate(validation, priors, monitor, 0)
    paired = {}
    for name, result in results.items():
        patients = result["patient_predictions"]
        paired[name] = {
            f"updated_fusion_minus_{reference}": paired_difference(
                patients["updated_fusion"],
                patients[reference],
                cfg["paired_patient_bootstrap_draws"],
                cfg["seed"],
            )
            for reference in [
                "recent_fvc",
                "recent_two_slope",
                "updated_clinical",
                "static_fusion",
            ]
        }
    if locked != {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}:
        raise AssertionError("Fitted monitoring parameters changed during evaluation")
    write(output / "evaluations.json", results)
    summary = {
        "status": "completed_training_only_time_ordered_replay",
        "fit": fit["selected_parameters"],
        "fitting_patients": 65,
        "reused_validation_patients": 29,
        "metrics": {k: v["metrics"] for k, v in results.items()},
        "paired_comparisons": paired,
        "no_future_PFT_used_before_its_assessment": True,
        "validation_used_for_hyperparameters": False,
        "clinical_coverage_established": False,
        "fresh_independent_validation": False,
        "model_weights_unchanged_during_evaluation": True,
        "fit_device": cfg["device"],
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / "src/lungct/sequential_monitor.py",
                Path(__file__),
                args.config,
            ]
        },
    }
    write(output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
