#!/usr/bin/env python3
"""Nested training-patient assessment of a small time-aware FVC update policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.dynamic_blend import base_predictions, fit_convex_weights
from lungct.monitor_refinement_v2 import (
    MonitorRefinementV2,
    choose_gate,
    gate_grid,
    innovation_forecast,
)
from lungct.regularized_fusion import (
    RegularizedFusionPredictor,
    batched_solve,
    fit_transforms,
    kernel_components,
    patient_errors,
    select_candidate,
    slope_statistics,
)
from lungct.sequential_monitor import fit_monitor


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prior_candidates():
    base = {
        "banks": [],
        "pca_components": 0,
        "clinical_kind": "linear",
        "clinical_scale": 1.0,
        "clinical_alpha": 1.0,
        "image_kind": "none",
        "image_scale": 1.0,
        "image_alpha": None,
    }
    bank_names = ["qwen_base_clinical", "nv_reason", "glint"]
    candidates = [
        base,
        {
            **base,
            "banks": bank_names,
            "pca_components": 4,
            "image_kind": "linear",
            "image_alpha": 100.0,
        },
        {
            **base,
            "banks": bank_names,
            "pca_components": 4,
            "clinical_alpha": 10.0,
            "image_kind": "linear",
            "image_alpha": 10.0,
        },
        {
            **base,
            "banks": bank_names,
            "pca_components": 16,
            "clinical_alpha": 100.0,
            "image_kind": "rbf",
            "image_scale": 0.5,
            "image_alpha": 1.0,
        },
    ]
    for candidate in candidates:
        candidate["candidate_id"] = hashlib.sha256(
            json.dumps(candidate, sort_keys=True).encode()
        ).hexdigest()[:16]
    return candidates


def load_training(config):
    path = ROOT / config["training_manifest"]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row.get("task") == "fibrosis"]
    if len(rows) != config["expected_patients"] or any(
        r.get("split") != "train" for r in rows
    ):
        raise ValueError("Only the current 65 fitting fibrosis patients may enter")
    if len({r["patient_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training patient")
    slope_statistics(rows)
    banks, receipts = {}, {config["training_manifest"]: sha(path)}
    for name, manifest_name in config["banks"].items():
        manifest_path = ROOT / manifest_name
        manifest = json.loads(manifest_path.read_text())
        by_id = {r["patient_id"]: r for r in manifest["records"]}
        if len(by_id) != len(manifest["records"]):
            raise ValueError("Duplicate frozen-feature identity")
        arrays = []
        receipts[manifest_name] = sha(manifest_path)
        for row in rows:
            entry = by_id[row["patient_id"]]
            array_path = ROOT / entry["features_path"]
            digest = sha(array_path)
            if digest != entry.get("features_sha256", entry.get("feature_sha256")):
                raise ValueError("Frozen training feature checksum mismatch")
            value = np.asarray(np.load(array_path, allow_pickle=False), float).reshape(
                -1
            )
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite frozen feature")
            arrays.append(value)
            receipts[str(array_path.relative_to(ROOT))] = digest
        banks[name] = np.stack(arrays)
    return rows, banks, receipts


def cases(rows, updates, start=2):
    result = []
    for row in rows:
        ordered = sorted(row["targets"], key=lambda r: r["week"])
        if len(ordered) <= start:
            continue
        history = [
            {"week": t["week"], "fvc_ml": t["fvc_ml"]} for t in ordered[:updates]
        ]
        future = ordered[start:]
        if any(t["week"] <= history[-1]["week"] for t in future):
            raise ValueError("History cannot reach forecast targets")
        result.append(
            (
                row,
                history,
                np.array([t["week"] for t in future], float),
                np.array([t["fvc_ml"] for t in future], float),
            )
        )
    return result


class Trainer:
    def __init__(self, rows, banks, config, output):
        self.rows, self.banks, self.config, self.output = rows, banks, config, output
        self.candidates = prior_candidates()
        self.gates = gate_grid()
        self.pipeline_fits = 0
        self.static_cuda_solves = 0
        self.noise_candidates_fitted = 0

    def subset(self, indices):
        return [self.rows[i] for i in indices], {
            k: v[indices] for k, v in self.banks.items()
        }

    def fit_pipeline(self, indices, name):
        """All transformations, hyperparameters and noise fit within this set."""
        tr, banks = self.subset(indices)
        n = len(tr)
        splitter = KFold(
            self.config["prior_selection_folds"],
            shuffle=True,
            random_state=self.config["seed"],
        )
        slopes = np.full((len(self.candidates), n), np.nan)
        fold_ids = np.full(n, -1)
        for fold, (fit, held) in enumerate(splitter.split(np.arange(n))):
            fit_rows = [tr[i] for i in fit]
            held_rows = [tr[i] for i in held]
            fb, hb = ({k: v[idx] for k, v in banks.items()} for idx in [fit, held])
            transforms = fit_transforms(fit_rows, fb, 16, tuple(banks))
            kernels, cross, _ = kernel_components(
                transforms, held_rows, hb, self.candidates
            )
            weights, response = slope_statistics(fit_rows)
            predicted, _ = batched_solve(
                kernels, cross, weights, response, self.config["device"]
            )
            slopes[:, held] = predicted
            fold_ids[held] = fold
            self.static_cuda_solves += len(self.candidates)
        selection = select_candidate(
            patient_errors(tr, slopes), fold_ids, self.candidates
        )
        selected_slopes = slopes[selection["selected_index"]]
        prior = RegularizedFusionPredictor.fit(
            tr,
            banks,
            selection["selected_candidate"],
            self.config["device"],
            {
                "projection_fit_components": 16,
                "bank_order": list(banks),
                "fitting_patient_ids": [r["patient_id"] for r in tr],
                "role": "nested_training_only_monitor_refinement_v2",
            },
        )
        self.static_cuda_solves += 2
        monitor, noise_fit = fit_monitor(
            tr, selected_slopes, self.config["noise_grid"], self.config["device"]
        )
        self.noise_candidates_fitted += len(noise_fit["candidates"])
        weights = {}
        by_id = dict(zip([r["patient_id"] for r in tr], selected_slopes, strict=True))
        for count in self.config["updates"]:
            x, y, ids = [], [], []
            for row, history, weeks, truth in cases(tr, count):
                x.append(
                    base_predictions(
                        row,
                        by_id[row["patient_id"]],
                        history,
                        weeks,
                        history[-1]["week"],
                        monitor,
                    )
                )
                y.extend(truth)
                ids.extend([row["patient_id"]] * len(truth))
            weights[str(count)], _ = fit_convex_weights(
                np.concatenate(x),
                np.asarray(y),
                np.asarray(ids),
                self.config["convex_penalty"],
            )
        self.pipeline_fits += 1
        write(
            self.output / "fits" / f"{name}.json",
            {
                "fitting_patient_ids": [r["patient_id"] for r in tr],
                "prior_selection": selection,
                "noise_parameters": noise_fit["selected_parameters"],
                "convex_weights": {k: v.tolist() for k, v in weights.items()},
                "prior_selection_is_inside_this_fitting_set": True,
                "training_nuisance_errors_are_not_performance_estimates": True,
            },
        )
        return prior, monitor, weights

    def select_gates(self, indices, name):
        """Each inner held-out patient is excluded from every nuisance fit."""
        rows, _ = self.subset(indices)
        ids = [r["patient_id"] for r in rows]
        id_position = {pid: i for i, pid in enumerate(ids)}
        errors = {
            str(k): np.full((len(self.gates), len(rows)), np.nan)
            for k in self.config["updates"]
        }
        fold_ids = np.full(len(rows), -1)
        splitter = KFold(
            self.config["gate_inner_folds"],
            shuffle=True,
            random_state=self.config["seed"] + 1,
        )
        receipts = []
        for fold, (fit, held) in enumerate(splitter.split(np.arange(len(rows)))):
            fit_indices, held_indices = indices[fit], indices[held]
            pipeline = self.fit_pipeline(fit_indices, f"{name}_inner_{fold}")
            held_rows, held_banks = self.subset(held_indices)
            slopes = pipeline[0].slopes(held_rows, held_banks)["slope_1000ml_per_year"]
            by_id = dict(zip([r["patient_id"] for r in held_rows], slopes, strict=True))
            for count in self.config["updates"]:
                for row, history, weeks, truth in cases(held_rows, count):
                    position = id_position[row["patient_id"]]
                    for c, gate in enumerate(self.gates):
                        pred, _ = innovation_forecast(
                            row,
                            by_id[row["patient_id"]],
                            history,
                            weeks,
                            history[-1]["week"],
                            gate,
                        )
                        errors[str(count)][c, position] = np.abs(pred - truth).mean()
            fold_ids[held] = fold
            receipts.append(
                {
                    "fold": fold,
                    "fitting_patient_ids": [
                        self.rows[i]["patient_id"] for i in fit_indices
                    ],
                    "held_out_patient_ids": [
                        self.rows[i]["patient_id"] for i in held_indices
                    ],
                    "prior_noise_and_convex_nuisance_refitted_without_held_out_patients": True,
                }
            )
        selections = {
            str(count): choose_gate(errors[str(count)], fold_ids, self.gates)
            for count in self.config["updates"]
        }
        write(
            self.output / "gate_selection" / f"{name}.json",
            {"fold_receipts": receipts, "selections": selections},
        )
        return {key: value["selected_gate"] for key, value in selections.items()}


def score_panel(rows):
    result = {}
    for count in [1, 2]:
        subset = [r for r in rows if r["updates"] == count]
        result[str(count)] = {}
        for method in ["static", "latest", "GP", "convex", "refined"]:
            result[str(count)][method] = {
                "patients": len(subset),
                "visits": sum(len(r["truth_ml"]) for r in subset),
                "patient_MAE_ml": float(
                    np.mean(
                        [
                            np.abs(np.asarray(r[method]) - r["truth_ml"]).mean()
                            for r in subset
                        ]
                    )
                ),
                "patient_RMSE_ml": float(
                    np.sqrt(
                        np.mean(
                            [
                                np.square(np.asarray(r[method]) - r["truth_ml"]).mean()
                                for r in subset
                            ]
                        )
                    )
                ),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/monitor_refinement_v2.json"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output, checkpoint = ROOT / config["output_dir"], ROOT / config["checkpoint_dir"]
    if output.exists() or checkpoint.exists():
        raise FileExistsError(
            "Use new versioned output paths; prior artifacts are immutable"
        )
    output.mkdir(parents=True)
    started = time.monotonic()
    dependencies = [
        Path(__file__),
        ROOT / "src/lungct/monitor_refinement_v2.py",
        ROOT / "src/lungct/regularized_fusion.py",
        ROOT / "src/lungct/multi_encoder_fusion.py",
        ROOT / "src/lungct/dynamic_blend.py",
        ROOT / "src/lungct/sequential_monitor.py",
        args.config,
    ]
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in dependencies}
    write(
        output / "protocol_lock.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "config": config,
            "source_sha256": source_hashes,
            "prior_candidates": prior_candidates(),
            "gate_candidates": gate_grid(),
            "outside_fitting65_outcomes_permitted": False,
            "outer_outputs_not_used_for_selection": True,
        },
    )
    torch.set_num_threads(config["cpu_threads"])
    with threadpool_limits(limits=config["cpu_threads"]):
        rows, banks, receipts = load_training(config)
        trainer = Trainer(rows, banks, config, output)
        if (
            len(trainer.candidates) != config["prior_candidate_budget"]
            or len(trainer.gates) != config["innovation_gate_candidate_budget"]
        ):
            raise ValueError("Locked candidate budget changed")
        all_indices = np.arange(len(rows))
        splitter = KFold(
            config["outer_folds"], shuffle=True, random_state=config["seed"] + 2
        )
        panel, fold_receipts = [], []
        for fold, (fit, held) in enumerate(splitter.split(all_indices)):
            gates = trainer.select_gates(fit, f"outer_{fold}")
            prior, monitor, weights = trainer.fit_pipeline(fit, f"outer_{fold}_refit")
            held_rows, held_banks = trainer.subset(held)
            slopes = prior.slopes(held_rows, held_banks)["slope_1000ml_per_year"]
            by_id = dict(zip([r["patient_id"] for r in held_rows], slopes, strict=True))
            for count in config["updates"]:
                for row, history, weeks, truth in cases(held_rows, count):
                    parts = base_predictions(
                        row,
                        by_id[row["patient_id"]],
                        history,
                        weeks,
                        history[-1]["week"],
                        monitor,
                    )
                    refined, gains = innovation_forecast(
                        row,
                        by_id[row["patient_id"]],
                        history,
                        weeks,
                        history[-1]["week"],
                        gates[str(count)],
                    )
                    panel.append(
                        {
                            "patient_id": row["patient_id"],
                            "fold": fold,
                            "updates": count,
                            "forecast_weeks": weeks.tolist(),
                            "truth_ml": truth.tolist(),
                            "static": parts[:, 0].tolist(),
                            "latest": parts[:, 1].tolist(),
                            "GP": parts[:, 2].tolist(),
                            "convex": (parts @ weights[str(count)]).tolist(),
                            "refined": refined.tolist(),
                            "effective_gain": gains.tolist(),
                            "selected_gate": gates[str(count)],
                        }
                    )
            fold_receipts.append(
                {
                    "fold": fold,
                    "fitting_patient_ids": [rows[i]["patient_id"] for i in fit],
                    "held_out_patient_ids": [rows[i]["patient_id"] for i in held],
                    "gates": gates,
                    "selected_prior": prior.candidate,
                    "noise_parameters": monitor.parameters,
                }
            )
            print(
                json.dumps(
                    {
                        "completed_outer_fold": fold,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
        
        final_gates = trainer.select_gates(all_indices, "final")
        final_prior, final_monitor, final_weights = trainer.fit_pipeline(
            all_indices, "final_refit"
        )
        model = MonitorRefinementV2(
            final_prior, final_monitor, final_weights, final_gates
        )
        provenance = {
            "training_patients": len(rows),
            "source_sha256": source_hashes,
            "inputs_sha256": receipts,
            "nested_outer_predictions_are_training_development_only": True,
            "candidate_families_historically_informed": True,
            "outside_fitting65_outcomes_opened": False,
            "outer_folds": config["outer_folds"],
        }
        model.save(checkpoint, provenance)
        loaded = MonitorRefinementV2.load(checkpoint)
        first, history, weeks, _ = cases(rows, 1)[0]
        first_index = next(
            i for i, row in enumerate(rows) if row["patient_id"] == first["patient_id"]
        )
        features = {k: v[first_index] for k, v in banks.items()}
        served = loaded.predict(first, features, history, weeks, history[-1]["week"])
        direct = model.predict(first, features, history, weeks, history[-1]["week"])
        if served != direct:
            raise AssertionError("Loaded model did not reproduce direct inference")
        for name, digest in source_hashes.items():
            if sha(ROOT / name) != digest:
                raise AssertionError("Pinned source changed during fitting")
        write(output / "outer_patient_predictions.json", panel)
        write(output / "outer_fold_receipts.json", fold_receipts)
        paired = {}
        rng = np.random.default_rng(config["seed"])
        for count in config["updates"]:
            subset = [r for r in panel if r["updates"] == count]
            paired[str(count)] = {}
            for reference in ["static", "latest", "GP", "convex"]:
                diff = np.asarray(
                    [
                        np.abs(np.asarray(r["refined"]) - r["truth_ml"]).mean()
                        - np.abs(np.asarray(r[reference]) - r["truth_ml"]).mean()
                        for r in subset
                    ]
                )
                samples = diff[
                    rng.integers(
                        0, len(diff), (config["paired_bootstrap_draws"], len(diff))
                    )
                ].mean(1)
                paired[str(count)][reference] = {
                    "refined_minus_reference_patient_MAE_ml": float(diff.mean()),
                    "conditional_patient_resampling_CI95_ml": np.quantile(
                        samples, [0.025, 0.975]
                    ).tolist(),
                }
        summary = {
            "status": "completed_nested_training_patient_development_only",
            "fitting_patients": len(rows),
            "metrics": score_panel(panel),
            "paired_comparisons": paired,
            "selected_final_gates": final_gates,
            "selected_final_prior": final_prior.candidate,
            "outer_gate_selection_counts": {
                str(k): dict(
                    Counter(
                        json.dumps(r["gates"][str(k)], sort_keys=True)
                        for r in fold_receipts
                    )
                )
                for k in config["updates"]
            },
            "pipeline_fits": trainer.pipeline_fits,
            "actual_CUDA_prior_candidate_solves": trainer.static_cuda_solves,
            "actual_CUDA_noise_candidate_fits": trainer.noise_candidates_fitted,
            "device": config["device"],
            "outside_fitting65_outcomes_opened": False,
            "all_outer_patients_excluded_from_all_associated_fits": True,
            "fresh_independent_validation": False,
            "candidate_families_historically_informed": True,
            "prior_hyperparameters_refit_within_each_applicable_fitting_set": True,
            "bootstrap_limit": "Conditional resampling of patient errors; does not repeat fitting or establish external uncertainty",
            "loaded_checkpoint_exact_prediction_parity": True,
            "elapsed_seconds": time.monotonic() - started,
            "source_sha256": source_hashes,
        }
        write(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
