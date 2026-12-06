"""Patient-cross-fitted convex aggregation of fixed pretrained-feature models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from lungct.clinical_transport import ClinicalTransportModel, observed_targets
from lungct.regularized_fusion import RegularizedFusionPredictor


def visit_design(records, base_slopes):
    """Liters, years and weights whose sum is one for each patient panel average."""
    slopes = np.asarray(base_slopes, dtype=np.float64)
    if (
        slopes.ndim != 2
        or slopes.shape[0] != len(records)
        or not len(records)
        or not np.isfinite(slopes).all()
    ):
        raise ValueError("Need finite patient-by-base annual slopes")
    design, outcome, weight = [], [], []
    for row, (times, change) in zip(slopes, observed_targets(records), strict=True):
        design.append(times[:, None] * row[None])
        outcome.append(change)
        weight.append(np.full(len(times), 1 / (len(records) * len(times))))
    return np.concatenate(design), np.concatenate(outcome), np.concatenate(weight)


def stack_objective(weights, design, outcome, visit_weight, penalty, delta=0.05):
    """Smoothed absolute forecast loss plus shrinkage toward clinical base zero."""
    weights = np.asarray(weights, dtype=np.float64)
    residual = design @ weights - outcome
    absolute = np.abs(residual)
    loss = np.where(
        absolute <= delta,
        residual**2 / (2 * delta),
        absolute - delta / 2,
    )
    prior = np.zeros_like(weights)
    prior[0] = 1
    difference = weights - prior
    value = visit_weight @ loss + penalty * (difference @ difference)
    gradient = design.T @ (visit_weight * np.clip(residual / delta, -1, 1))
    gradient += 2 * penalty * difference
    return float(value), gradient


def fit_stack_weights(records, base_slopes, penalty, huber_delta=0.05):
    if (
        not np.isfinite(penalty)
        or penalty < 0
        or not np.isfinite(huber_delta)
        or huber_delta <= 0
    ):
        raise ValueError("Use a nonnegative penalty and positive Huber delta")
    design, outcome, visit_weight = visit_design(records, base_slopes)
    count = design.shape[1]
    anchor = np.zeros(count)
    anchor[0] = 1
    starts = [anchor, np.full(count, 1 / count)]
    fitted = []
    for start in starts:
        result = minimize(
            stack_objective,
            start,
            args=(design, outcome, visit_weight, penalty, huber_delta),
            jac=True,
            method="SLSQP",
            bounds=[(0, 1)] * count,
            constraints={
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones_like(w),
            },
            options={"maxiter": 2000, "ftol": 1e-12},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f"Convex stack optimization failed: {result.message}")
        values = np.clip(result.x, 0, 1)
        values /= values.sum()
        objective, _ = stack_objective(
            values, design, outcome, visit_weight, penalty, huber_delta
        )
        fitted.append(
            (objective, float(np.linalg.norm(values - anchor)), values, result)
        )
    objective, _, weights, result = min(fitted, key=lambda item: (item[0], item[1]))
    if (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-12):
        raise ValueError("Stack weights violated the probability simplex")
    return weights, {
        "penalty": float(penalty),
        "huber_delta_liters": float(huber_delta),
        "objective": objective,
        "iterations": int(result.nit),
        "solver": "SLSQP analytic gradient, convex objective, two deterministic starts",
        "weights_sum": float(weights.sum()),
        "patient_weighting": "Equal patient contribution, mean over that patient's actual future visits",
    }


def candidate_paths(records, base_slopes, penalties, delta=0.05):
    count = np.asarray(base_slopes).shape[1]
    anchor = np.zeros(count)
    anchor[0] = 1
    weights, receipts = [anchor], [{"kind": "fixed_clinical_vertex"}]
    for penalty in penalties:
        fitted, receipt = fit_stack_weights(records, base_slopes, penalty, delta)
        weights.append(fitted)
        receipts.append(receipt)
    return np.stack(weights), receipts


def select_path(errors, fold_ids, penalties):
    """Training CV minimum; one-SE is a separate conservative secondary role."""
    errors, fold_ids = np.asarray(errors, float), np.asarray(fold_ids)
    if (
        errors.shape != (len(penalties) + 1, len(fold_ids))
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Incomplete training-only stack selection errors")
    means = errors.mean(1)
    minimum = float(means.min())
    tied = np.flatnonzero(means <= minimum + 1e-8)
    priority = lambda i: float("inf") if i == 0 else penalties[i - 1]
    selected = int(max(tied, key=priority))
    folds = sorted(set(fold_ids))
    fold_means = np.asarray([errors[selected, fold_ids == f].mean() for f in folds])
    se = float(fold_means.std(ddof=1) / np.sqrt(len(folds))) if len(folds) > 1 else 0.0
    eligible = np.flatnonzero(means <= means[selected] + se + 1e-12)
    conservative = int(max(eligible, key=priority))
    return {
        "selected_index": selected,
        "selected_penalty": None if selected == 0 else penalties[selected - 1],
        "selected_cv_mae_ml": float(means[selected]),
        "one_se_index": conservative,
        "one_se_penalty": None if conservative == 0 else penalties[conservative - 1],
        "one_se_cv_mae_ml": float(means[conservative]),
        "best_fold_mean_standard_error_ml": se,
        "all_cv_mae_ml": means.tolist(),
        "rule": "Minimum training CV patient MAE; numerical ties favor clinical anchor then stronger shrinkage. One-SE role is secondary.",
    }


class StackedForecastPredictor:
    def __init__(self, models, names, weights, metadata=None):
        self.models, self.names = list(models), tuple(names)
        self.weights = np.asarray(weights, dtype=float)
        self.metadata = metadata or {}
        if (
            len(self.models) != len(self.names)
            or self.weights.shape != (len(self.models),)
            or not len(self.models)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
            or not np.isclose(self.weights.sum(), 1, atol=1e-10)
        ):
            raise ValueError("Need named base models and nonnegative sum-one weights")

    def slopes(self, records, bank_features):
        base = []
        fallback = []
        for model in self.models:
            if isinstance(model, ClinicalTransportModel):
                base.append(model.slopes(records))
                fallback.append(np.zeros(len(records), dtype=bool))
            else:
                output = model.slopes(records, bank_features)
                base.append(output["slope_1000ml_per_year"])
                fallback.append(output["clinical_fallback"])
        matrix = np.column_stack(base)
        return {
            "slope_1000ml_per_year": matrix @ self.weights,
            "base_slopes_1000ml_per_year": matrix,
            "base_names": self.names,
            "weights": self.weights.copy(),
            "weighted_base_clinical_fallback": (
                np.column_stack(fallback) & (self.weights > 1e-12)[None]
            ).any(1),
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
            raise ValueError("Use finite nonnegative baseline-relative times")
        baseline = np.asarray([r["baseline_fvc_ml"] for r in records], dtype=float)
        output["fvc_ml"] = (
            baseline[:, None] + 1000 * output["slope_1000ml_per_year"][:, None] * times
        )
        return output

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        members = []
        for name, model in zip(self.names, self.models, strict=True):
            member = directory / "bases" / name
            model.save(member)
            members.append(
                {
                    "name": name,
                    "path": str(member.relative_to(directory)),
                    "kind": "clinical_transport"
                    if isinstance(model, ClinicalTransportModel)
                    else "regularized_fusion",
                    "config_sha256": hashlib.sha256(
                        (member / "model_config.json").read_bytes()
                    ).hexdigest(),
                }
            )
        payload = {
            "model_type": "patient_cross_fitted_convex_stack_v1",
            "weights": self.weights.tolist(),
            "members": members,
            "metadata": self.metadata,
            "pretrained_parameters_updated": 0,
            "clinical_validation_established": False,
        }
        (directory / "model_config.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "model_config.json").read_text())
        if config.get("model_type") != "patient_cross_fitted_convex_stack_v1":
            raise ValueError("Unsupported stacked predictor")
        models, names = [], []
        for member in config["members"]:
            path = directory / member["path"]
            if (
                hashlib.sha256((path / "model_config.json").read_bytes()).hexdigest()
                != member["config_sha256"]
            ):
                raise ValueError("Stack member configuration changed")
            loader = (
                ClinicalTransportModel
                if member["kind"] == "clinical_transport"
                else RegularizedFusionPredictor
            )
            models.append(loader.load(path))
            names.append(member["name"])
        return cls(models, names, config["weights"], config["metadata"])
