#!/usr/bin/env python3
"""OSIC-only clinical selection followed by one retrospective COMET replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_transport import (
    FEATURE_NAMES,
    ClinicalTransportModel,
    baseline_features,
    evaluate_slopes,
    observed_targets,
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_osic(path, split, expected):
    if split not in {"train", "validation"}:
        raise ValueError(
            "Only current fitting and reused validation OSIC partitions permitted"
        )
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    rows = [row for row in rows if row.get("task") == "fibrosis"]
    ids = [str(row["patient_id"]) for row in rows]
    if (
        len(rows) != expected
        or len(set(ids)) != expected
        or any(row["split"] != split for row in rows)
    ):
        raise ValueError("OSIC split identity or patient count changed")
    baseline_features(rows)
    observed_targets(rows)
    return rows


def read_comet(path, expected):
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    ids = [str(row["patient_id"]) for row in rows]
    if len(rows) != expected or len(set(ids)) != expected:
        raise ValueError("COMET patient identities or count changed")
    if any(
        row.get("source") != "GEO_GSE132607" or row.get("features_path") is not None
        for row in rows
    ):
        raise ValueError("Expected the released clinical-only COMET source")
    baseline_features(rows)
    observed_targets(rows)
    return rows


def select_candidate(scores, candidates):
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.shape[0] != len(candidates)
        or scores.ndim != 2
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need finite candidate-by-patient OOF errors")
    means = scores.mean(axis=1)
    index = min(
        range(len(candidates)),
        key=lambda i: (
            means[i],
            candidates[i]["family"] != "ridge",
            -candidates[i]["alpha"],
        ),
    )
    return index


def paired_comparison(selected, reference, seed):
    ids = [row["patient_id"] for row in selected["patient_predictions"]]
    if ids != [row["patient_id"] for row in reference["patient_predictions"]]:
        raise ValueError("Paired comparison patient order mismatch")
    difference = np.asarray(
        [
            a["mae_ml"] - b["mae_ml"]
            for a, b in zip(
                selected["patient_predictions"],
                reference["patient_predictions"],
                strict=True,
            )
        ]
    )
    rng = np.random.default_rng(seed)
    boot = difference[
        rng.integers(0, len(difference), size=(4000, len(difference)))
    ].mean(axis=1)
    return {
        "difference": "selected minus baseline-FVC persistence; negative favors selected",
        "mean_patient_MAE_difference_ml": float(difference.mean()),
        "descriptive_paired_patient_bootstrap_95CI_ml": np.quantile(
            boot, [0.025, 0.975]
        ).tolist(),
        "bootstrap_samples": 4000,
        "scope": "Conditional retrospective replay; not fresh clinical validation or a prospective uncertainty interval",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/clinical_transport.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output, checkpoint = ROOT / cfg["output_dir"], ROOT / cfg["checkpoint_dir"]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol_lock.json").exists():
        raise FileExistsError("Choose fresh clinical transport paths")
    torch.set_num_threads(4)
    if cfg["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Configured CUDA solver is unavailable")
    started = time.monotonic()
    events = []

    def event(name):
        events.append(
            {
                "event": name,
                "utc": datetime.now(UTC).isoformat(),
                "elapsed_seconds": time.monotonic() - started,
            }
        )

    training_path = ROOT / cfg["training_manifest"]
    train = read_osic(training_path, "train", cfg["expected_training_patients"])
    candidates = [
        {"family": family, "alpha": alpha}
        for family in cfg["families"]
        for alpha in cfg["alphas"]
    ]
    folds = list(
        KFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(train)
    )
    assignments = np.full(len(train), -1, dtype=int)
    for fold, (_, holdout) in enumerate(folds):
        assignments[holdout] = fold
    lock = {
        "config": cfg,
        "feature_names": list(FEATURE_NAMES),
        "candidates": candidates,
        "training_manifest_sha256": sha(training_path),
        "script_sha256": sha(__file__),
        "model_module_sha256": sha(ROOT / "src/lungct/clinical_transport.py"),
        "fold_assignments": [
            {"patient_id": row["patient_id"], "fold": int(fold)}
            for row, fold in zip(train, assignments, strict=True)
        ],
        "no_downstream_Qwen_or_image_features": True,
        "COMET_outcomes_not_read_before_selection": True,
        "old_test_and_calibration_not_used": True,
    }
    write(output / "protocol_lock.json", lock)
    event("osic_protocol_and_folds_locked_before_COMET_read")
    score_matrix = np.zeros((len(candidates), len(train)))
    cv_results = []
    with threadpool_limits(limits=4):
        for ci, candidate in enumerate(candidates):
            oof = np.full(len(train), np.nan)
            fold_details = []
            for fold, (fit_idx, holdout_idx) in enumerate(folds):
                fit = [train[i] for i in fit_idx]
                holdout = [train[i] for i in holdout_idx]
                model = ClinicalTransportModel.fit(
                    fit,
                    **candidate,
                    huber_delta_liters=cfg["huber_delta_liters"],
                    device=cfg["device"],
                )
                oof[holdout_idx] = model.slopes(holdout)
                result = evaluate_slopes(holdout, oof[holdout_idx])
                fold_details.append(
                    {
                        "fold": fold,
                        "fit_patients": len(fit),
                        "holdout_patients": len(holdout),
                        "metrics": result["metrics"],
                        "fold_only_mean": model.mean.tolist(),
                        "fold_only_scale": model.scale.tolist(),
                        "fit_details": model.fit_details,
                    }
                )
            result = evaluate_slopes(train, oof)
            score_matrix[ci] = [row["mae_ml"] for row in result["patient_predictions"]]
            cv_results.append(
                {"candidate": candidate, "folds": fold_details, "out_of_fold": result}
            )
            print(
                json.dumps(
                    {
                        "candidate": candidate,
                        "OOF_MAE_ml": result["metrics"]["patient_weighted_mae_ml"],
                    }
                ),
                flush=True,
            )
        winner = select_candidate(score_matrix, candidates)
        selected = ClinicalTransportModel.fit(
            train,
            **candidates[winner],
            huber_delta_liters=cfg["huber_delta_liters"],
            device=cfg["device"],
        )
    write(output / "cv_results.json", cv_results)
    selected.save(
        checkpoint / "selected",
        provenance={
            "selection_training_source_sha256": sha(training_path),
            "Qwen_features_used": False,
            "COMET_fitting_or_selection": False,
        },
    )
    selector = {
        "candidate_index": winner,
        "candidate": candidates[winner],
        "OSIC_only_OOF_metrics": cv_results[winner]["out_of_fold"]["metrics"],
        "all_candidate_OOF_MAE_ml": score_matrix.mean(axis=1).tolist(),
        "selection_objective": cfg["primary_selection"],
        "checkpoint": str((checkpoint / "selected").relative_to(ROOT)),
        "checkpoint_sha256": {
            str(path.relative_to(checkpoint / "selected")): sha(path)
            for path in (checkpoint / "selected").iterdir()
            if path.is_file()
        },
        "COMET_outcomes_read": False,
    }
    write(output / "selector_lock.json", selector)
    selector_sha = sha(output / "selector_lock.json")
    event("OSIC_only_selector_and_full_training_weights_locked_before_COMET_read")
    comet_path = ROOT / cfg["comet_manifest"]
    comet = read_comet(comet_path, cfg["expected_comet_patients"])
    event("COMET_outcomes_opened_once_for_retrospective_transport_evaluation")
    validation_path = ROOT / cfg["validation_manifest"]
    validation = read_osic(
        validation_path, "validation", cfg["expected_validation_patients"]
    )
    sets = {
        "OSIC_fitting": train,
        "OSIC_reused_validation": validation,
        "COMET_retrospective_transport": comet,
    }
    evaluations = {}
    for name, records in sets.items():
        selected_result = evaluate_slopes(records, selected.slopes(records))
        persistence = evaluate_slopes(records, np.zeros(len(records)))
        evaluations[name] = {
            "selected": selected_result,
            "baseline_FVC_persistence": persistence,
            "paired_comparison": paired_comparison(
                selected_result, persistence, cfg["seed"]
            ),
        }
    assert sha(output / "selector_lock.json") == selector_sha
    write(output / "evaluations.json", evaluations)
    event("all_replay_metrics_written_selector_unchanged")
    receipt = {
        "status": "completed_OSIC_selected_retrospective_COMET_transport",
        "selected_candidate": candidates[winner],
        "selector_sha256_before_and_after_evaluation": selector_sha,
        "all_scaling_and_fitting_folds_use_only_OSIC_training_patients": True,
        "COMET_used_for_fit_or_hyperparameter_choice": False,
        "COMET_is_fresh_independent_validation": False,
        "source_manifests_sha256": {
            "OSIC_training": sha(training_path),
            "OSIC_reused_validation": sha(validation_path),
            "COMET": sha(comet_path),
        },
        "folds": cfg["folds"],
        "candidates": len(candidates),
        "clinical_coefficients_including_intercept": 6,
        "ridge_solver_device": cfg["device"],
        "pretrained_or_downstream_Qwen_parameters_updated": 0,
        "events": events,
        "seconds": time.monotonic() - started,
        "summary": {
            name: {
                key: value["metrics"]
                for key, value in content.items()
                if key != "paired_comparison"
            }
            for name, content in evaluations.items()
        },
    }
    write(output / "summary.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
