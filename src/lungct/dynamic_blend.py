"""Small convex forecast mixtures after one or two explicitly available PFTs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from lungct.sequential_monitor import TrajectoryMonitor

BASE_METHODS = ("static_prior", "latest_fvc", "GP_updated")


def objective(
    weights,
    predictions_liters,
    truth_liters,
    visit_weights,
    regularization=1e-3,
    smoothing_liters=1e-6,
):
    residual = predictions_liters @ weights - truth_liters
    absolute = np.sqrt(residual**2 + smoothing_liters**2)
    centered = weights - 1 / 3
    value = visit_weights @ absolute + regularization * (centered @ centered)
    gradient = (
        predictions_liters.T @ (visit_weights * residual / absolute)
        + 2 * regularization * centered
    )
    return float(value), gradient


def fit_convex_weights(
    predictions_ml, truth_ml, patient_index, regularization=1e-3, smoothing_liters=1e-6
):
    predictions, truth = np.asarray(predictions_ml, float), np.asarray(truth_ml, float)
    patients = np.asarray(patient_index)
    if (
        predictions.ndim != 2
        or predictions.shape[1] != 3
        or truth.shape != (len(predictions),)
        or patients.shape != truth.shape
        or not len(truth)
        or not np.isfinite(predictions).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError(
            "Need three finite base forecasts and a target/patient per future visit"
        )
    if (
        not np.isfinite([regularization, smoothing_liters]).all()
        or regularization <= 0
        or smoothing_liters <= 0
    ):
        raise ValueError("Positive fixed penalty and numerical smoothing required")
    ids, counts = np.unique(patients, return_counts=True)
    frequency = dict(zip(ids.tolist(), counts.tolist(), strict=True))
    visit_weights = np.asarray([1 / (len(ids) * frequency[pid]) for pid in patients])
    result = minimize(
        objective,
        np.full(3, 1 / 3),
        args=(
            predictions / 1000,
            truth / 1000,
            visit_weights,
            regularization,
            smoothing_liters,
        ),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda _w: np.ones(3)}
        ],
        options={"maxiter": 10000, "ftol": 1e-13},
    )
    weights = np.clip(result.x, 0, 1)
    weights /= weights.sum()
    if (
        not result.success
        or not np.isfinite(weights).all()
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError(f"Convex mixture did not converge: {result.message}")
    return weights, {
        "training_patients": len(ids),
        "future_visits": len(truth),
        "fitting_patient_MAE_ml": float(
            visit_weights @ np.abs(predictions @ weights - truth)
        ),
        "objective_liters": float(result.fun),
        "iterations": int(result.nit),
        "loss": "Equal-patient mean-visit MAE in liters, smoothed at0.001mL for optimization, plus1e-3 squared distance from uniform weights",
        "regularization": regularization,
        "smoothing_liters": smoothing_liters,
        "training_score_is_unbiased_OOF_estimate": False,
        "nuisance_monitor_parameters_fitted_on_all_training_patients": True,
    }


def base_predictions(
    record, prior_slope, observations, weeks, assessment_week, monitor
):
    posterior = monitor.predict(
        record, prior_slope, observations, weeks, assessment_week
    )
    times = (np.asarray(weeks, float) - float(record["baseline_week"])) / 52
    static = float(record["baseline_fvc_ml"]) + 1000 * float(prior_slope) * times
    ordered = sorted(observations, key=lambda r: r["week"])
    latest = ordered[-1]["fvc_ml"] if ordered else record["baseline_fvc_ml"]
    return np.column_stack(
        (static, np.full(len(times), latest, float), posterior["mean_fvc_ml"])
    )


class DynamicBlend:
    def __init__(self, weights_by_updates, monitor):
        self.weights = {
            str(key): np.asarray(value, float)
            for key, value in weights_by_updates.items()
        }
        if set(self.weights) != {"1", "2"} or any(
            w.shape != (3,)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not np.isclose(w.sum(), 1, atol=1e-10)
            for w in self.weights.values()
        ):
            raise ValueError(
                "Need nonnegative, unit-sum three-way weights for exactly one/two updates"
            )
        self.monitor = monitor

    def predict(self, record, prior_slope, observations, weeks, assessment_week):
        if len(observations) not in {1, 2}:
            raise ValueError(
                "The blend was fitted for exactly one or two available follow-up PFTs"
            )
        predictions = base_predictions(
            record, prior_slope, observations, weeks, assessment_week, self.monitor
        )
        weights = self.weights[str(len(observations))]
        combined = predictions @ weights
        return {
            "week": np.asarray(weeks, float).tolist(),
            "mean_fvc_ml": combined.tolist(),
            "observations_used": len(observations),
            "assessment_week": float(assessment_week),
            "weights_used": dict(zip(BASE_METHODS, weights.tolist(), strict=True)),
            "component_predictions_ml": {
                name: predictions[:, i].tolist() for i, name in enumerate(BASE_METHODS)
            },
            "uncertainty_status": "Point forecast mixture; GP-component bands are not blend prediction intervals",
        }

    def save(self, directory, monitor_checkpoint, provenance=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = directory / "weights.json"
        state.write_text(
            json.dumps(
                {key: value.tolist() for key, value in self.weights.items()}, indent=2
            )
            + "\n"
        )
        parent = Path(monitor_checkpoint).resolve()
        identity = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in parent.iterdir()
            if p.is_file()
        }
        config = {
            "model_type": "training_only_dynamic_convex_blend_v1",
            "base_methods": list(BASE_METHODS),
            "weights_sha256": hashlib.sha256(state.read_bytes()).hexdigest(),
            "monitor_checkpoint": str(parent),
            "monitor_checkpoint_sha256": identity,
            "provenance": provenance or {},
            "clinical_validation_established": False,
            "new_fitted_weights": 6,
            "independent_simplex_degrees_of_freedom": 4,
        }
        (directory / "model_config.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "model_config.json").read_text())
        state = directory / "weights.json"
        if (
            config.get("model_type") != "training_only_dynamic_convex_blend_v1"
            or config.get("base_methods") != list(BASE_METHODS)
            or hashlib.sha256(state.read_bytes()).hexdigest()
            != config["weights_sha256"]
        ):
            raise ValueError("Dynamic-blend model type or weights changed")
        parent = Path(config["monitor_checkpoint"])
        identity = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in parent.iterdir()
            if p.is_file()
        }
        if identity != config["monitor_checkpoint_sha256"]:
            raise ValueError("Pinned trajectory-monitor checkpoint changed")
        return cls(json.loads(state.read_text()), TrajectoryMonitor.load(parent))
