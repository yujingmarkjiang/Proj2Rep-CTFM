'Training-fold-only regularized fusion of frozen image features and physiology.'

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from lungct.multi_encoder_fusion import (
    BANK_ORDER,
    clinical_features,
    fit_projection,
    project,
)


def slope_statistics(records):
    """Sufficient statistics for equal-patient/equal-visit anchored FVC MSE."""
    weights, response = [], []
    for record in records:
        baseline = float(record["baseline_fvc_ml"])
        baseline_week = float(record["baseline_week"])
        landmark = float(record["landmark_week"])
        if not np.isfinite([baseline, baseline_week, landmark]).all() or baseline <= 0:
            raise ValueError("Baseline FVC and measurement clocks must be finite")
        targets = record["targets"]
        weeks = np.asarray([r["week"] for r in targets], dtype=float)
        values = np.asarray([r["fvc_ml"] for r in targets], dtype=float)
        if (
            not len(weeks)
            or not np.isfinite(np.r_[weeks, values]).all()
            or (values <= 0).any()
            or (weeks <= landmark).any()
            or len(np.unique(weeks)) != len(weeks)
        ):
            raise ValueError("Need unique, finite, positive future FVC measurements")
        elapsed = (weeks - baseline_week) / 52
        if (elapsed <= 0).any():
            raise ValueError("Future target must follow the actual baseline PFT")
        for target, value in zip(targets, elapsed, strict=True):
            if "elapsed_years" in target and not np.isclose(
                target["elapsed_years"], value, atol=1e-10, rtol=1e-10
            ):
                raise ValueError("Stored target timing disagrees with baseline clock")
        weight = float(np.mean(elapsed**2))
        weights.append(weight)
        response.append(float(np.mean(elapsed * (values - baseline) / 1000) / weight))
    return np.asarray(weights), np.asarray(response)


def patient_errors(records, slopes):
    """Return candidate-by-patient forecast MAE; future times are evaluation only."""
    slopes = np.asarray(slopes, dtype=float)
    if slopes.ndim == 1:
        slopes = slopes[None]
    if (
        slopes.ndim != 2
        or slopes.shape[1] != len(records)
        or not np.isfinite(slopes).all()
    ):
        raise ValueError("Need finite candidate-by-patient slopes")
    errors = []
    for i, record in enumerate(records):
        times = (
            np.asarray([r["week"] for r in record["targets"]]) - record["baseline_week"]
        ) / 52
        truth = np.asarray([r["fvc_ml"] for r in record["targets"]])
        predicted = record["baseline_fvc_ml"] + 1000 * slopes[:, i, None] * times
        errors.append(np.abs(predicted - truth).mean(axis=1))
    return np.column_stack(errors)


def candidate_grid(config):
    candidates = []
    for clinical_kind, scale in [("linear", 1.0)] + [
        ("rbf", float(value)) for value in config["rbf_scales"]
    ]:
        for alpha in config["clinical_alphas"]:
            candidates.append(
                {
                    "banks": [],
                    "pca_components": 0,
                    "clinical_kind": clinical_kind,
                    "clinical_scale": scale,
                    "clinical_alpha": float(alpha),
                    "image_kind": "none",
                    "image_scale": 1.0,
                    "image_alpha": None,
                }
            )
    for banks, components, image, ca, ia in itertools.product(
        config["bank_sets"],
        config["pca_components"],
        [("linear", 1.0)] + [("rbf", float(s)) for s in config["rbf_scales"]],
        config["clinical_alphas"],
        config["image_alphas"],
    ):
        candidates.append(
            {
                "banks": list(banks),
                "pca_components": int(components),
                "clinical_kind": "linear",
                "clinical_scale": 1.0,
                "clinical_alpha": float(ca),
                "image_kind": image[0],
                "image_scale": image[1],
                "image_alpha": float(ia),
            }
        )
    for candidate in candidates:
        encoded = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
        candidate["candidate_id"] = hashlib.sha256(encoded.encode()).hexdigest()[:16]
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate grid contains duplicates")
    return candidates


def squared_distances(a, b):
    return np.maximum(
        np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None] - 2 * a @ b.T, 0
    )


def median_distance(training):
    distances = squared_distances(training, training)
    positive = distances[np.triu_indices(len(training), k=1)]
    positive = positive[positive > 1e-12]
    return float(np.median(positive)) if len(positive) else 1.0


def fit_transforms(records, banks, components=16, active_banks=BANK_ORDER):
    values = clinical_features(records)
    mean, scale = values.mean(0), values.std(0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    clinical = (values - mean) / scale
    state = {
        "clinical_mean": mean,
        "clinical_scale": scale,
        "clinical_train": clinical,
        "clinical_median_distance": median_distance(clinical),
        "projections": {},
        "image_train": {},
        "training_rows": len(records),
    }
    for bank in active_banks:
        array = np.asarray(banks[bank], dtype=float)
        if (
            len(array) != len(records)
            or array.ndim != 2
            or not np.isfinite(array).all()
        ):
            raise ValueError("Fitting image arrays must be finite and patient-aligned")
        projection = fit_projection(array, components)
        state["projections"][bank] = projection
        state["image_train"][bank] = project(array, projection)
    return state


def transform_inputs(state, records, banks):
    clinical = (clinical_features(records) - state["clinical_mean"]) / state[
        "clinical_scale"
    ]
    images, availability = {}, {}
    for bank, projection in state["projections"].items():
        values = banks.get(bank)
        available = np.zeros(len(records), dtype=bool)
        scores = np.zeros((len(records), len(projection["components"])))
        if values is not None:
            values = np.asarray(values, dtype=float)
            if values.shape != (len(records), len(projection["mean"])):
                raise ValueError(f"Wrong feature shape for {bank}")
            available = np.isfinite(values).all(1)
            if (~available & ~np.isnan(values).all(1)).any():
                raise ValueError("Missing images require a whole-row NaN mask")
            if available.any():
                scores[available] = project(values[available], projection)
        images[bank], availability[bank] = scores, available
    return clinical, images, availability


def _kernel(first, training, kind, bandwidth, scale=1.0):
    if kind == "linear":
        return first @ training.T
    if kind == "rbf":
        return np.exp(-squared_distances(first, training) / (bandwidth * scale))
    raise ValueError("Unknown kernel kind")


def kernel_components(state, query_records, query_banks, candidates):
    """Compute all fixed candidate kernels after fitting only this training fold."""
    qc, qi, availability = transform_inputs(state, query_records, query_banks)
    tc = state["clinical_train"]
    clinical_kernels, image_kernels = {}, {}
    for c in candidates:
        key = (c["clinical_kind"], c["clinical_scale"])
        if key not in clinical_kernels:
            clinical_kernels[key] = (
                _kernel(tc, tc, key[0], state["clinical_median_distance"], key[1]) + 1,
                _kernel(qc, tc, key[0], state["clinical_median_distance"], key[1]) + 1,
            )
        for bank in c["banks"]:
            key = (bank, c["pca_components"], c["image_kind"], c["image_scale"])
            if key not in image_kernels:
                train = state["image_train"][bank][:, : key[1]]
                query = qi[bank][:, : key[1]]
                bandwidth = median_distance(train)
                factor = key[1] if key[2] == "linear" else 1
                image_kernels[key] = (
                    _kernel(train, train, key[2], bandwidth, key[3]) / factor,
                    _kernel(query, train, key[2], bandwidth, key[3]) / factor,
                )
    train_stack, query_stack = [], []
    for c in candidates:
        ck = clinical_kernels[(c["clinical_kind"], c["clinical_scale"])]
        train, query = ck[0] / c["clinical_alpha"], ck[1] / c["clinical_alpha"]
        if c["banks"]:
            terms = [
                image_kernels[
                    (bank, c["pca_components"], c["image_kind"], c["image_scale"])
                ]
                for bank in c["banks"]
            ]
            train = train + sum(k[0] for k in terms) / (len(terms) * c["image_alpha"])
            query = query + sum(k[1] for k in terms) / (len(terms) * c["image_alpha"])
        train_stack.append(train)
        query_stack.append(query)
    return np.stack(train_stack), np.stack(query_stack), availability


def batched_solve(
    kernels, cross_kernels, weights, response, device="cpu", chunk_size=128
):
    """Float64 GPU/CPU dual solves; neural/foundation weights are never updated."""
    kernels = np.asarray(kernels, dtype=float)
    cross = np.asarray(cross_kernels, dtype=float)
    weights, response = np.asarray(weights), np.asarray(response)
    n = len(weights)
    if (
        kernels.ndim != 3
        or kernels.shape[1:] != (n, n)
        or cross.ndim != 3
        or cross.shape[0] != len(kernels)
        or cross.shape[2] != n
        or response.shape != (n,)
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
        or not np.isfinite(response).all()
        or not np.isfinite(kernels).all()
        or not np.isfinite(cross).all()
    ):
        raise ValueError("Invalid kernel regression arrays")
    sw = torch.as_tensor(np.sqrt(weights), device=device, dtype=torch.float64)
    y = torch.as_tensor(response, device=device, dtype=torch.float64)
    predictions, duals = [], []
    with torch.no_grad():
        for start in range(0, len(kernels), chunk_size):
            k = torch.as_tensor(
                kernels[start : start + chunk_size], device=device, dtype=torch.float64
            )
            q = torch.as_tensor(
                cross[start : start + chunk_size], device=device, dtype=torch.float64
            )
            matrix = (
                sw[None, :, None] * k * sw[None, None, :]
                + torch.eye(n, device=device, dtype=torch.float64)[None]
            )
            rhs = (sw * y).expand(len(k), n).unsqueeze(-1)
            dual = torch.linalg.solve(matrix, rhs).squeeze(-1) * sw
            pred = (q @ dual.unsqueeze(-1)).squeeze(-1)
            if not torch.isfinite(pred).all() or not torch.isfinite(dual).all():
                raise ValueError("Kernel solve produced nonfinite parameters")
            predictions.append(pred.cpu().numpy())
            duals.append(dual.cpu().numpy())
    return np.concatenate(predictions), np.concatenate(duals)


def select_candidate(patient_mae, fold_ids, candidates):
    errors = np.asarray(patient_mae, dtype=float)
    folds = np.asarray(fold_ids)
    if errors.shape != (len(candidates), len(folds)) or not np.isfinite(errors).all():
        raise ValueError("Every candidate must have finite OOF patient errors")
    means = errors.mean(1)
    minimum = int(np.argmin(means))
    fold_means = np.asarray(
        [errors[minimum, folds == f].mean() for f in sorted(set(folds))]
    )
    se = (
        float(fold_means.std(ddof=1) / np.sqrt(len(fold_means)))
        if len(fold_means) > 1
        else 0.0
    )
    eligible = np.flatnonzero(means <= means[minimum] + se + 1e-12)

    def simplicity(i):
        c = candidates[i]
        nonlinear = int(c["clinical_kind"] == "rbf" or c["image_kind"] == "rbf")
        return (
            len(c["banks"]),
            nonlinear,
            c["pca_components"],
            -c["clinical_alpha"],
            -(c["image_alpha"] or 0),
            means[i],
            c["candidate_id"],
        )

    selected = int(min(eligible, key=simplicity))
    return {
        "selected_index": selected,
        "minimum_mean_index": minimum,
        "selected_candidate": candidates[selected],
        "minimum_mean_candidate": candidates[minimum],
        "selected_oof_mae_ml": float(means[selected]),
        "minimum_oof_mae_ml": float(means[minimum]),
        "one_se_threshold_ml": float(means[minimum] + se),
        "best_across_fold_mean_se_ml": se,
        "eligible_candidates": len(eligible),
        "rule": "Training-only one-SE heuristic from best candidate's fold-mean MAEs; fewer banks, linear kernels, fewer PCs, stronger shrinkage; not a confidence interval",
    }


class RegularizedFusionPredictor:
    """Frozen image-feature regression head with exact clinical fallback."""

    def __init__(self, state, candidate, dual, fallback_dual, metadata=None):
        self.state, self.candidate = state, candidate
        self.dual, self.fallback_dual = np.asarray(dual), np.asarray(fallback_dual)
        self.metadata = metadata or {}

    @classmethod
    def fit(cls, records, banks, candidate, device="cpu", metadata=None):
        width = (metadata or {}).get(
            "projection_fit_components", max(1, candidate["pca_components"])
        )
        state = fit_transforms(records, banks, width, candidate["banks"])
        kernels, cross, _ = kernel_components(state, records, banks, [candidate])
        w, y = slope_statistics(records)
        _, dual = batched_solve(kernels, cross, w, y, device)
        clinical = {**candidate, "banks": [], "image_kind": "none", "image_alpha": None}
        kernels, cross, _ = kernel_components(state, records, banks, [clinical])
        _, fallback = batched_solve(kernels, cross, w, y, device)
        return cls(state, candidate, dual[0], fallback[0], metadata)

    def slopes(self, records, bank_features):
        _, cross, availability = kernel_components(
            self.state, records, bank_features, [self.candidate]
        )
        result = cross[0] @ self.dual
        missing = np.zeros(len(records), dtype=bool)
        for bank in self.candidate["banks"]:
            missing |= ~availability[bank]
        if missing.any():
            clinical = {
                **self.candidate,
                "banks": [],
                "image_kind": "none",
                "image_alpha": None,
            }
            _, baseline_cross, _ = kernel_components(
                self.state, records, {}, [clinical]
            )
            result[missing] = (baseline_cross[0] @ self.fallback_dual)[missing]
        return {
            "slope_1000ml_per_year": result,
            "clinical_fallback": missing,
            "availability_mask": {
                bank: availability.get(bank, np.zeros(len(records), bool))
                for bank in self.metadata.get(
                    "bank_order",
                    list(dict.fromkeys([*BANK_ORDER, *self.state["projections"]])),
                )
            },
        }

    def predict(self, records, bank_features, elapsed_years):
        output = self.slopes(records, bank_features)
        times = np.asarray(elapsed_years, dtype=float)
        if times.ndim == 1:
            times = np.broadcast_to(times[None], (len(records), len(times)))
        if (
            times.ndim != 2
            or times.shape[0] != len(records)
            or not np.isfinite(times).all()
            or (times < 0).any()
        ):
            raise ValueError("Use finite nonnegative baseline-relative forecast times")
        baseline = clinical_features(records)[:, 0] * 1000
        output["fvc_ml"] = (
            baseline[:, None] + 1000 * output["slope_1000ml_per_year"][:, None] * times
        )
        return output

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = self.state
        arrays = {
            k: np.asarray(state[k])
            for k in [
                "clinical_mean",
                "clinical_scale",
                "clinical_train",
                "clinical_median_distance",
                "training_rows",
            ]
        }
        arrays.update(dual=self.dual, fallback_dual=self.fallback_dual)
        for bank, projection in state["projections"].items():
            arrays[f"{bank}__train_scores"] = state["image_train"][bank]
            for key, value in projection.items():
                arrays[f"{bank}__projection__{key}"] = value
        np.savez_compressed(directory / "model.npz", **arrays)
        config = {
            "model_type": "training_cv_frozen_feature_kernel_ridge_v1",
            "candidate": self.candidate,
            "metadata": self.metadata,
            "state_sha256": hashlib.sha256(
                (directory / "model.npz").read_bytes()
            ).hexdigest(),
            "pretrained_parameters_updated": 0,
            "clinical_use_validated": False,
        }
        (directory / "model_config.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "model_config.json").read_text())
        if config.get("model_type") != "training_cv_frozen_feature_kernel_ridge_v1":
            raise ValueError("Unsupported regularized predictor type")
        if (
            hashlib.sha256((directory / "model.npz").read_bytes()).hexdigest()
            != config["state_sha256"]
        ):
            raise ValueError("Regularized predictor state checksum changed")
        with np.load(directory / "model.npz", allow_pickle=False) as bundle:
            state = {
                k: np.asarray(bundle[k])
                for k in [
                    "clinical_mean",
                    "clinical_scale",
                    "clinical_train",
                    "clinical_median_distance",
                    "training_rows",
                ]
            }
            state["projections"], state["image_train"] = {}, {}
            for bank in config["candidate"]["banks"]:
                prefix = f"{bank}__projection__"
                state["projections"][bank] = {
                    k[len(prefix) :]: np.asarray(bundle[k])
                    for k in bundle.files
                    if k.startswith(prefix)
                }
                state["image_train"][bank] = np.asarray(bundle[f"{bank}__train_scores"])
            dual, fallback = (
                np.asarray(bundle["dual"]),
                np.asarray(bundle["fallback_dual"]),
            )
        return cls(state, config["candidate"], dual, fallback, config["metadata"])
