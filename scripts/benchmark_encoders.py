#!/usr/bin/env python3
"""Nested patient CV of frozen native CT encoders and online FVC updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    partial = Path(path).with_suffix(Path(path).suffix + ".tmp")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def clinical(record):
    return [
        record["baseline_fvc_ml"] / 1000,
        record["baseline_percent"] / 100,
        record["baseline_age"] / 100,
        record["baseline_week"] / 52,
        record["landmark_week"] / 52,
        float(record["baseline_sex"] == "Female"),
        float(record["baseline_smoking_status"] == "Ex-smoker"),
        float(record["baseline_smoking_status"] == "Currently smokes"),
        float(record["baseline_smoking_status"] == "Never smoked"),
    ]


def folds(indices, ids, n, seed):
    ordered = sorted(
        indices, key=lambda i: hashlib.sha256(f"{seed}:{ids[i]}".encode()).hexdigest()
    )
    return [np.asarray(ordered[k::n], dtype=int) for k in range(n)]


def fit_features(covariates, images, train, predict, cfg):
    scaler = StandardScaler().fit(covariates[train])
    ctrain = np.column_stack([scaler.transform(covariates[train]), np.ones(len(train))])
    cnew = np.column_stack(
        [scaler.transform(covariates[predict]), np.ones(len(predict))]
    )
    ztrain, znew, image_scaler, pca = None, None, None, None
    if images is not None:
        image_scaler = StandardScaler().fit(images[train])
        pca = PCA(
            n_components=min(cfg["pca_components"], len(train) - 1, images.shape[1]),
            whiten=cfg["pca_whiten"],
            svd_solver="randomized",
            random_state=cfg["seed"],
        )
        ztrain = pca.fit_transform(image_scaler.transform(images[train]))
        znew = pca.transform(image_scaler.transform(images[predict]))
        if not np.isfinite(ztrain).all() or not np.isfinite(znew).all():
            raise ValueError("Nonfinite train-only PCA projection")
    return ctrain, cnew, ztrain, znew, scaler, image_scaler, pca


def design(c, z, clinical_penalty, image_penalty):
    if z is None:
        return c
    return np.column_stack([c, z * np.sqrt(clinical_penalty / image_penalty)])


def fit_slope(matrix, records, clinical_penalty):
    gram = clinical_penalty * np.eye(matrix.shape[1])
    rhs = np.zeros(matrix.shape[1])
    for x, record in zip(matrix, records, strict=True):
        dt = np.asarray(
            [(r["week"] - record["baseline_week"]) / 52 for r in record["targets"]]
        )
        y = np.asarray(
            [
                (r["fvc_ml"] - record["baseline_fvc_ml"]) / 1000
                for r in record["targets"]
            ]
        )
        gram += np.outer(x, x) * np.mean(dt**2)
        rhs += x * np.mean(dt * y)
    return np.linalg.solve(gram, rhs)


def patient_errors(slopes, records):
    errors, squared = [], []
    for slope, record in zip(slopes, records, strict=True):
        dt = np.asarray(
            [(r["week"] - record["baseline_week"]) / 52 for r in record["targets"]]
        )
        target = np.asarray([r["fvc_ml"] for r in record["targets"]])
        e = record["baseline_fvc_ml"] + 1000 * slope * dt - target
        errors.append(float(np.abs(e).mean()))
        squared.append(float((e**2).mean()))
    return np.asarray(errors), np.asarray(squared)


def search(name, images, covariates, records, train, validation, cfg):
    ids = [r["patient_id"] for r in records]
    splits = folds(train, ids, cfg["inner_folds"], cfg["seed"] + 41)
    grid = [
        (ac, ai)
        for ac in cfg["clinical_penalties"]
        for ai in (cfg["image_penalties"] if images is not None else [None])
    ]
    scores = {pair: [] for pair in grid}
    for held in splits:
        fit = np.asarray(sorted(set(train) - set(held)), dtype=int)
        ct, cv, zt, zv, *_ = fit_features(covariates, images, fit, held, cfg)
        fit_rows, held_rows = [records[i] for i in fit], [records[i] for i in held]
        for ac, ai in grid:
            coefficient = fit_slope(design(ct, zt, ac, ai), fit_rows, ac)
            slopes = design(cv, zv, ac, ai) @ coefficient
            scores[ac, ai].extend(patient_errors(slopes, held_rows)[0].tolist())
    best = min(
        grid, key=lambda pair: (np.mean(scores[pair]), -(pair[1] or 0), -pair[0])
    )
    ac, ai = best
    ct, cv, zt, zv, scaler, image_scaler, pca = fit_features(
        covariates, images, train, validation, cfg
    )
    coefficient = fit_slope(design(ct, zt, ac, ai), [records[i] for i in train], ac)
    slopes = design(cv, zv, ac, ai) @ coefficient
    errors, squared = patient_errors(slopes, [records[i] for i in validation])
    return {
        "candidate": name,
        "clinical_penalty": ac,
        "image_penalty": ai,
        "inner_mae_ml": float(np.mean(scores[best])),
        "patient_indices": validation.tolist(),
        "slopes": slopes.tolist(),
        "patient_mae_ml": errors.tolist(),
        "patient_mse_ml2": squared.tolist(),
        "dimensions": 0 if images is None else images.shape[1],
        "preprocessing": scaler,
        "image_scaler": image_scaler,
        "pca": pca,
        "coefficients": coefficient,
        "validation_grid": [
            {"clinical_penalty": a, "image_penalty": b, "mae_ml": float(np.mean(v))}
            for (a, b), v in scores.items()
        ],
    }


def worker(name, images, covariates, records, train, held, cfg, fold):
    with threadpool_limits(limits=2):
        start = time.monotonic()
        output = search(name, images, covariates, records, train, held, cfg)
        output.update(outer_fold=fold, elapsed_seconds=time.monotonic() - start)
        return output


def report_metrics(rows):
    frame = pd.DataFrame(rows)
    grouped = frame.groupby("patient_id", sort=True)
    mae = grouped.error_ml.apply(lambda x: float(x.abs().mean()))
    mse = grouped.error_ml.apply(lambda x: float((x * x).mean()))
    result = {
        "patients": len(mae),
        "observations": len(frame),
        "mae_ml": float(mae.mean()),
        "rmse_ml": float(np.sqrt(mse.mean())),
    }
    if "lo_ml" in frame:
        result["interval_level"] = 0.9
        result["empirical_coverage"] = float(grouped.covered.mean().mean())
        result["mean_interval_width_ml"] = float(
            grouped.interval_width_ml.mean().mean()
        )
    return result


def paired_interval(first, second, samples, seed):
    difference = np.asarray(first) - np.asarray(second)
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(
        difference, size=(samples, len(difference)), replace=True
    ).mean(1)
    return {
        "mean_difference_ml": float(difference.mean()),
        "ci95_ml": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "patient_count": len(difference),
        "negative_favors_first": True,
        "limitation": "Patient bootstrap conditional on overlapping CV training folds; exploratory uncertainty",
    }


def load_banks(cfg, ids):
    bank, receipts = {"clinical": None}, {}
    paths = {"ctfm_64": ROOT / "results/osic_features_20261114/manifest.json"}
    paths.update(
        {
            name: ROOT / f"results/encoder_benchmark/features/{name}/manifest.json"
            for name in cfg["encoders"]
            if name != "ctfm_64"
        }
    )
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required encoder has not completed: {name}")
        receipt = json.loads(path.read_text())
        if receipt.get("encoder_trainable_parameters") != 0 or not receipt.get(
            "encoder_parameters_and_buffers_unchanged"
        ):
            raise ValueError(f"Encoder was not verified frozen: {name}")
        records = {r["patient_id"]: r for r in receipt["records"]}
        if len(records) != len(receipt["records"]) or not set(ids).issubset(records):
            raise ValueError(f"Missing/duplicate development features for {name}")
        default_variant = (
            "global"
            if name == "ctfm_64"
            else ("dual_embedding" if name == "radfinder" else "regional")
        )
        variants = [(default_variant, "features_path", "features_sha256")]
        if all("global_features_path" in records[patient] for patient in ids):
            variants.append(
                ("global", "global_features_path", "global_features_sha256")
            )
        for variant, field, hash_field in variants:
            arrays = []
            for patient in ids:
                row = records[patient]
                feature_path = ROOT / row[field]
                if sha(feature_path) != row[hash_field]:
                    raise ValueError("Feature content identifier mismatch")
                array = np.load(feature_path, allow_pickle=False).reshape(-1)
                if not np.isfinite(array).all():
                    raise ValueError("Nonfinite encoder feature")
                arrays.append(array)
            matrix = np.stack(arrays).astype(np.float64)
            if np.std(matrix, axis=0).max() <= 0:
                raise ValueError("Constant feature bank")
            bank[f"{name}/{variant}"] = matrix
        receipts[name] = {
            "manifest": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "variants": [v[0] for v in variants],
            "source_status": receipt.get("status"),
        }
    return bank, receipts


def sequential_rows(outputs, records, train_by_fold, cfg):
    from lungct.trajectory import TrajectoryState, estimate_noise

    rows = []
    for fold in sorted(train_by_fold):
        candidates = [r for r in outputs if r["outer_fold"] == fold]
        chosen = min(
            candidates,
            key=lambda r: (r["inner_mae_ml"], r["dimensions"], r["candidate"]),
        )
        clinical_result = next(r for r in candidates if r["candidate"] == "clinical")
        noise = estimate_noise([records[i] for i in train_by_fold[fold]])
        sigma, tau = noise["measurement_sd_ml"], noise["slope_sd_ml_per_year"]
        for j, i in enumerate(chosen["patient_indices"]):
            record = records[i]
            priors = {
                "selected_state": chosen["slopes"][j] * 1000,
                "clinical_state": clinical_result["slopes"][j] * 1000,
            }
            states = {
                name: TrajectoryState(
                    record["baseline_week"],
                    record["baseline_fvc_ml"],
                    slope,
                    sigma,
                    tau,
                    process_noise=cfg["state_process_noise"],
                )
                for name, slope in priors.items()
            }
            initial = {
                name: TrajectoryState(
                    record["baseline_week"],
                    record["baseline_fvc_ml"],
                    slope,
                    sigma,
                    tau,
                    process_noise=cfg["state_process_noise"],
                )
                for name, slope in priors.items()
            }
            history = [(record["baseline_week"], record["baseline_fvc_ml"])]
            targets = sorted(record["targets"], key=lambda r: r["week"])
            last_update = max(cfg["state_updates"])
            common_lower = (
                targets[last_update - 1]["week"]
                if last_update
                else record["landmark_week"]
            ) + cfg["state_forecast_lead_weeks"][0]
            common_upper = record["landmark_week"] + cfg["state_forecast_lead_weeks"][1]
            common_weeks = {
                r["week"] for r in targets if common_lower <= r["week"] <= common_upper
            }
            for count in cfg["state_updates"]:
                if count:
                    observation = targets[count - 1]
                    history.append((observation["week"], observation["fvc_ml"]))
                    for state in states.values():
                        state.observe(observation["week"], observation["fvc_ml"])
                landmark = record["landmark_week"] if count == 0 else history[-1][0]
                lead_low, lead_high = cfg["state_forecast_lead_weeks"]
                future = [
                    r for r in targets if lead_low <= r["week"] - landmark <= lead_high
                ]
                if not future:
                    continue
                weeks = np.asarray([r["week"] for r in future])
                forecasts = {
                    name: state.forecast(
                        weeks, interval_level=cfg["state_interval_level"]
                    )
                    for name, state in states.items()
                }
                forecasts.update(
                    {
                        f"frozen_{name}": state.forecast(
                            weeks, interval_level=cfg["state_interval_level"]
                        )
                        for name, state in initial.items()
                    }
                )
                for name, forecast in forecasts.items():
                    for k, target in enumerate(future):
                        mean = float(forecast["mean"][k])
                        lo = float(forecast["lo"][k])
                        hi = float(forecast["hi"][k])
                        rows.append(
                            {
                                "patient_id": record["patient_id"],
                                "outer_fold": fold,
                                "model": name,
                                "updates": count,
                                "forecast_landmark_week": landmark,
                                "target_week": target["week"],
                                "observed_fvc_ml": target["fvc_ml"],
                                "prediction_ml": mean,
                                "error_ml": mean - target["fvc_ml"],
                                "lo_ml": lo,
                                "hi_ml": hi,
                                "covered": lo <= target["fvc_ml"] <= hi,
                                "interval_width_ml": hi - lo,
                                "selected_encoder": chosen["candidate"],
                                "common_future_target": target["week"] in common_weeks,
                            }
                        )
                for name in ["latest_persistence", "history_linear"]:
                    if name == "latest_persistence" or len(history) < 2:
                        predictions = np.full(len(weeks), history[-1][1])
                    else:
                        h = np.asarray(history)
                        coef = np.linalg.lstsq(
                            np.column_stack(
                                [np.ones(len(h)), (h[:, 0] - h[0, 0]) / 52]
                            ),
                            h[:, 1],
                            rcond=None,
                        )[0]
                        predictions = (
                            np.column_stack(
                                [np.ones(len(weeks)), (weeks - h[0, 0]) / 52]
                            )
                            @ coef
                        )
                    for k, target in enumerate(future):
                        rows.append(
                            {
                                "patient_id": record["patient_id"],
                                "outer_fold": fold,
                                "model": name,
                                "updates": count,
                                "forecast_landmark_week": landmark,
                                "target_week": target["week"],
                                "observed_fvc_ml": target["fvc_ml"],
                                "prediction_ml": float(predictions[k]),
                                "error_ml": float(predictions[k] - target["fvc_ml"]),
                                "selected_encoder": chosen["candidate"],
                                "common_future_target": target["week"] in common_weeks,
                            }
                        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/encoder_benchmark_v2.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/encoder_benchmark/nested_development",
    )
    parser.add_argument("--jobs", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh benchmark output directory")
    cfg = json.loads(args.config.read_text())
    source = ROOT / "results/osic_forecast_20261114/cohort.json"
    cohort = json.loads(source.read_text())
    records = sorted(
        [
            r
            for r in cohort["records"]
            if cohort["patient_split"][r["patient_id"]] != "test"
        ],
        key=lambda r: r["patient_id"],
    )
    ids = [r["patient_id"] for r in records]
    bank, receipts = load_banks(cfg, ids)
    covariates = np.asarray([clinical(r) for r in records])
    args.output.mkdir(parents=True)
    save(
        args.output / "locked_config.json",
        dict(
            **cfg,
            script_sha256=sha(__file__),
            source_cohort_sha256=sha(source),
            development_patients=len(ids),
            old_test_patients_used=0,
            feature_receipts=receipts,
            candidate_dimensions={
                name: 0 if x is None else x.shape[1] for name, x in bank.items()
            },
        ),
    )
    all_indices = np.arange(len(ids))
    outer = folds(all_indices, ids, cfg["outer_folds"], cfg["seed"])
    train_by_fold = {
        fold: np.asarray(sorted(set(all_indices) - set(held)), dtype=int)
        for fold, held in enumerate(outer)
    }
    save(
        args.output / "folds.json",
        {
            "patient_ids": ids,
            "outer_validation": {
                str(k): [ids[i] for i in held] for k, held in enumerate(outer)
            },
            "old_test_not_evaluated": True,
        },
    )
    start = time.monotonic()
    with parallel_config(backend="loky", inner_max_num_threads=2):
        outputs = Parallel(n_jobs=args.jobs, max_nbytes="1M", verbose=5)(
            delayed(worker)(
                name, x, covariates, records, train_by_fold[fold], held, cfg, fold
            )
            for fold, held in enumerate(outer)
            for name, x in bank.items()
        )
    serial = [
        {
            k: v
            for k, v in r.items()
            if k not in ["preprocessing", "image_scaler", "pca", "coefficients"]
        }
        for r in outputs
    ]
    save(args.output / "fold_selection_and_metrics.json", serial)
    rankings = {}
    for name in bank:
        group = [r for r in outputs if r["candidate"] == name]
        rankings[name] = {
            "mae_ml": float(np.mean([e for r in group for e in r["patient_mae_ml"]])),
            "rmse_ml": float(
                np.sqrt(np.mean([e for r in group for e in r["patient_mse_ml2"]]))
            ),
            "feature_dimensions": 0 if bank[name] is None else bank[name].shape[1],
            "interpretation": "Candidate-wise nested-alpha out-of-fold ranking; choosing a winner from this table is exploratory",
        }
    selections = []
    selected_errors = {}
    clinical_errors = {}
    prediction_rows = []
    for fold, held in enumerate(outer):
        candidates = [r for r in outputs if r["outer_fold"] == fold]
        selected = min(
            candidates,
            key=lambda r: (r["inner_mae_ml"], r["dimensions"], r["candidate"]),
        )
        control = next(r for r in candidates if r["candidate"] == "clinical")
        selections.append(
            {
                "fold": fold,
                "selected_candidate": selected["candidate"],
                "inner_mae_ml": selected["inner_mae_ml"],
            }
        )
        for j, i in enumerate(held):
            selected_errors[ids[i]] = selected["patient_mae_ml"][j]
            clinical_errors[ids[i]] = control["patient_mae_ml"][j]
        for result in candidates:
            for j, i in enumerate(result["patient_indices"]):
                record = records[i]
                for target in record["targets"]:
                    prediction = (
                        record["baseline_fvc_ml"]
                        + (target["week"] - record["baseline_week"])
                        / 52
                        * 1000
                        * result["slopes"][j]
                    )
                    prediction_rows.append(
                        {
                            "patient_id": ids[i],
                            "outer_fold": fold,
                            "candidate": result["candidate"],
                            "target_week": target["week"],
                            "observed_fvc_ml": target["fvc_ml"],
                            "prediction_ml": float(prediction),
                            "error_ml": float(prediction - target["fvc_ml"]),
                        }
                    )
    pd.DataFrame(prediction_rows).to_csv(
        args.output / "static_oof_predictions.csv", index=False
    )
    selected_metrics = paired_interval(
        [selected_errors[p] for p in ids],
        [clinical_errors[p] for p in ids],
        cfg["bootstrap_resamples"],
        cfg["seed"],
    )
    save(args.output / "encoder_rankings.json", rankings)
    save(
        args.output / "nested_pipeline_vs_clinical.json",
        {
            "selections": selections,
            "nested_selected_mae_ml": float(np.mean(list(selected_errors.values()))),
            "nested_clinical_mae_ml": float(np.mean(list(clinical_errors.values()))),
            "paired": selected_metrics,
        },
    )
    sequential = sequential_rows(outputs, records, train_by_fold, cfg)
    pd.DataFrame(sequential).to_csv(
        args.output / "sequential_oof_predictions.csv", index=False
    )
    sequential_summary = {}
    for count in cfg["state_updates"]:
        stage = {}
        for name in sorted({r["model"] for r in sequential}):
            rows = [
                r for r in sequential if r["updates"] == count and r["model"] == name
            ]
            if rows:
                stage[name] = report_metrics(rows)
        sequential_summary[str(count)] = stage
    save(args.output / "sequential_metrics.json", sequential_summary)
    common_summary = {}
    for count in cfg["state_updates"]:
        common_summary[str(count)] = {}
        for name in sorted({r["model"] for r in sequential}):
            rows = [
                r
                for r in sequential
                if r["updates"] == count
                and r["model"] == name
                and r["common_future_target"]
            ]
            if rows:
                common_summary[str(count)][name] = report_metrics(rows)
    save(args.output / "common_future_metrics.json", common_summary)
    
    with parallel_config(backend="loky", inner_max_num_threads=2):
        final_options = Parallel(n_jobs=min(args.jobs, len(bank)))(
            delayed(worker)(
                name, x, covariates, records, all_indices, all_indices, cfg, -1
            )
            for name, x in bank.items()
        )
    best = min(
        final_options,
        key=lambda r: (r["inner_mae_ml"], r["dimensions"], r["candidate"]),
    )
    feature_state = {
        "clinical_mean": best["preprocessing"].mean_,
        "clinical_scale": best["preprocessing"].scale_,
        "coefficients": best["coefficients"],
    }
    if best["pca"] is not None:
        feature_state.update(
            image_mean=best["image_scaler"].mean_,
            image_scale=best["image_scaler"].scale_,
            pca_mean=best["pca"].mean_,
            pca_components=best["pca"].components_,
            pca_variance=best["pca"].explained_variance_,
        )
    np.savez(args.output / "selected_development_model.npz", **feature_state)
    selection = {
        k: best[k]
        for k in [
            "candidate",
            "clinical_penalty",
            "image_penalty",
            "inner_mae_ml",
            "dimensions",
        ]
    }
    save(
        args.output / "selected_development_model.json",
        dict(
            **selection,
            scope="Internal selection+fit on118developmentpatients; no new independent test result",
        ),
    )
    from lungct.trajectory import estimate_noise

    noise = estimate_noise(records)
    noise.update(
        process_noise=cfg["state_process_noise"],
        training_patient_ids=ids,
        scope="Fitted on development patients only; model-based intervals, not calibrated clinical uncertainty",
    )
    save(args.output / "final_training_noise.json", noise)
    summary = {
        "status": "completed_nested_development_benchmark",
        "development_patients": len(records),
        "old_test_evaluated": False,
        "candidates": len(bank),
        "encoder_banks": len(receipts),
        "pretrained_encoder_families": len(
            {"ctfm" if name.startswith("ctfm_") else name for name in receipts}
        ),
        "requested_pretrained_models": 6,
        "outer_folds": cfg["outer_folds"],
        "inner_folds": cfg["inner_folds"],
        "final_development_selection": selection,
        "nested_pipeline_mae_ml": float(np.mean(list(selected_errors.values()))),
        "clinical_baseline_mae_ml": float(np.mean(list(clinical_errors.values()))),
        "paired_difference": selected_metrics,
        "sequential_metrics": sequential_summary,
        "common_future_metrics": common_summary,
        "elapsed_seconds": time.monotonic() - start,
        "all_encoder_parameters_frozen": True,
        "clinical_validation": False,
        "claim_boundary": cfg["claim_boundary"],
    }
    save(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
