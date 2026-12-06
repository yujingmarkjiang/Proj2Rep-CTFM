'Regularized baseline-anchored annual and transient FVC components.'

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lungct.clinical_transport import observed_targets
from lungct.multi_encoder_fusion import CLINICAL_FEATURES, clinical_features


def candidate_grid(config):
    candidates = [
        {
            "kind": "persistence",
            "loss": "none",
            "slope_alpha": 1.0,
            "transient_alpha": None,
            "tau_weeks": None,
            "transient_features": "none",
        }
    ]
    for loss, slope_alpha in itertools.product(
        config["losses"], config["slope_alphas"]
    ):
        candidates.append(
            {
                "kind": "linear",
                "loss": loss,
                "slope_alpha": float(slope_alpha),
                "transient_alpha": None,
                "tau_weeks": None,
                "transient_features": "none",
            }
        )
    for loss, sa, da, tau, mode in itertools.product(
        config["losses"],
        config["slope_alphas"],
        config["transient_alphas"],
        config["tau_weeks"],
        config["transient_features"],
    ):
        candidates.append(
            {
                "kind": "two_scale",
                "loss": loss,
                "slope_alpha": float(sa),
                "transient_alpha": float(da),
                "tau_weeks": float(tau),
                "transient_features": mode,
            }
        )
    for candidate in candidates:
        validate_candidate(candidate)
        body = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
        candidate["candidate_id"] = hashlib.sha256(body.encode()).hexdigest()[:16]
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate grid contains duplicate configurations")
    return candidates


def validate_candidate(candidate):
    if candidate["kind"] not in {"persistence", "linear", "two_scale"}:
        raise ValueError("Unknown temporal model kind")
    if candidate["kind"] == "persistence":
        return
    if candidate["loss"] not in {"ridge", "huber"}:
        raise ValueError("Unknown fitting loss")
    if not np.isfinite(candidate["slope_alpha"]) or candidate["slope_alpha"] <= 0:
        raise ValueError("Positive finite annual-slope penalty required")
    if candidate["kind"] == "two_scale":
        values = [candidate["transient_alpha"], candidate["tau_weeks"]]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(
                "Positive finite transient penalty and time constant required"
            )
        if candidate["transient_features"] not in {"intercept", "clinical"}:
            raise ValueError("Unknown transient baseline feature map")


def time_basis(times, candidate):
    times = np.asarray(times, dtype=np.float64)
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Forecast time must be finite and nonnegative")
    validate_candidate(candidate)
    if candidate["kind"] != "two_scale":
        return np.zeros_like(times)
    return -np.expm1(-times / (candidate["tau_weeks"] / 52))


def standardized_design(records, mean, scale):
    values = clinical_features(records)
    return np.column_stack(((values - mean) / scale, np.ones(len(records))))


def training_design(records, mean, scale, candidate):
    """Each patient contributes the mean of their actual future-visit losses."""
    x = standardized_design(records, mean, scale)
    targets = observed_targets(records)
    rows, truth, weights, patient_index = [], [], [], []
    for i, (times, change) in enumerate(targets):
        annual = times[:, None] * x[i]
        if candidate["kind"] == "two_scale":
            z = np.ones(1) if candidate["transient_features"] == "intercept" else x[i]
            design = np.column_stack(
                (annual, time_basis(times, candidate)[:, None] * z)
            )
        else:
            design = annual
        rows.append(design)
        truth.append(change)
        weights.append(np.full(len(times), 1 / len(times)))
        patient_index.extend([i] * len(times))
    return (
        np.concatenate(rows),
        np.concatenate(truth),
        np.concatenate(weights),
        np.asarray(patient_index),
    )


def parameter_penalties(candidate, annual_width=10):
    result = np.full(annual_width, float(candidate["slope_alpha"]))
    if candidate["kind"] == "two_scale":
        width = 1 if candidate["transient_features"] == "intercept" else annual_width
        result = np.r_[result, np.full(width, float(candidate["transient_alpha"]))]
    return result


def robust_objective(beta, design, truth, weights, penalties, delta):
    """Convex visit-Huber objective and exact analytic derivative, in liters."""
    residual = design @ beta - truth
    clipped = np.clip(residual, -delta, delta)
    losses = np.where(
        np.abs(residual) <= delta,
        0.5 * residual**2,
        delta * (np.abs(residual) - 0.5 * delta),
    )
    value = weights @ losses + 0.5 * np.sum(penalties * beta**2)
    gradient = design.T @ (weights * clipped) + penalties * beta
    return float(value), gradient


@dataclass
class TwoScaleForecaster:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    candidate: dict
    huber_delta_liters: float
    fit_details: dict

    @classmethod
    def fit(cls, records, candidate, device="cpu", huber_delta_liters=0.2):
        validate_candidate(candidate)
        if len(records) < 2:
            raise ValueError("Need at least two fitting patients")
        if not np.isfinite(huber_delta_liters) or huber_delta_liters <= 0:
            raise ValueError("Positive finite Huber constant required")
        values = clinical_features(records)
        mean, scale = values.mean(0), values.std(0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        details = {
            "fitting_patients": len(records),
            "ridge_solver_device": str(device),
            "each_patient_weight": "mean of observed-visit losses",
            "intercepts_penalized": True,
        }
        if candidate["kind"] == "persistence":
            return cls(
                mean, scale, np.zeros(10), dict(candidate), huber_delta_liters, details
            )
        design, truth, weights, _ = training_design(records, mean, scale, candidate)
        penalties = parameter_penalties(candidate)
        with torch.no_grad():
            x = torch.as_tensor(design, dtype=torch.float64, device=device)
            y = torch.as_tensor(truth, dtype=torch.float64, device=device)
            w = torch.as_tensor(weights, dtype=torch.float64, device=device)
            p = torch.as_tensor(penalties, dtype=torch.float64, device=device)
            beta = (
                torch.linalg.solve(
                    x.T @ (w[:, None] * x) + torch.diag(p), x.T @ (w * y)
                )
                .cpu()
                .numpy()
            )
        if candidate["loss"] == "huber":
            from scipy.optimize import minimize

            result = minimize(
                robust_objective,
                beta,
                args=(design, truth, weights, penalties, huber_delta_liters),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 10000, "ftol": 1e-12, "gtol": 1e-8},
            )
            if not result.success or not np.isfinite(result.x).all():
                raise ValueError(f"Huber objective failed: {result.message}")
            beta = result.x
            details.update(
                huber_iterations=int(result.nit),
                objective=float(result.fun),
                gradient_norm=float(np.linalg.norm(result.jac)),
            )
        if not np.isfinite(beta).all():
            raise ValueError("Fitting produced nonfinite temporal coefficients")
        return cls(
            mean, scale, beta, dict(candidate), float(huber_delta_liters), details
        )

    def components(self, records):
        x = standardized_design(records, self.mean, self.scale)
        annual = x @ self.coefficients[:10]
        transient = np.zeros(len(records))
        if self.candidate["kind"] == "two_scale":
            z = (
                np.ones((len(records), 1))
                if self.candidate["transient_features"] == "intercept"
                else x
            )
            transient = z @ self.coefficients[10:]
        return {"annual_slope_liters": annual, "transient_liters": transient}

    def predict(self, records, elapsed_years):
        times = np.asarray(elapsed_years, dtype=np.float64)
        if times.ndim == 1:
            times = np.broadcast_to(times[None], (len(records), len(times)))
        if times.ndim != 2 or times.shape[0] != len(records):
            raise ValueError("Need shared time vector or patient-by-time array")
        basis = time_basis(times, self.candidate)
        components = self.components(records)
        baseline = np.asarray([float(record["baseline_fvc_ml"]) for record in records])
        result = baseline[:, None] + 1000 * (
            components["annual_slope_liters"][:, None] * times
            + components["transient_liters"][:, None] * basis
        )
        if not np.isfinite(result).all():
            raise ValueError("Forecasts became nonfinite")
        return result

    def save(self, directory, metadata=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "model.npz",
            mean=self.mean,
            scale=self.scale,
            coefficients=self.coefficients,
        )
        config = {
            "model_type": "baseline_anchored_two_scale_forecast_v1",
            "candidate": self.candidate,
            "feature_names": list(CLINICAL_FEATURES),
            "huber_delta_liters": self.huber_delta_liters,
            "fit_details": self.fit_details,
            "metadata": metadata or {},
            "clinical_validation_established": False,
            "state_sha256": hashlib.sha256(
                (directory / "model.npz").read_bytes()
            ).hexdigest(),
        }
        (directory / "model_config.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        cfg = json.loads((directory / "model_config.json").read_text())
        if cfg.get("model_type") != "baseline_anchored_two_scale_forecast_v1" or cfg[
            "feature_names"
        ] != list(CLINICAL_FEATURES):
            raise ValueError("Unsupported two-scale model or feature order")
        validate_candidate(cfg["candidate"])
        if (
            hashlib.sha256((directory / "model.npz").read_bytes()).hexdigest()
            != cfg["state_sha256"]
        ):
            raise ValueError("Two-scale predictor checksum changed")
        with np.load(directory / "model.npz", allow_pickle=False) as data:
            mean, scale, beta = (
                np.asarray(data[key]) for key in ["mean", "scale", "coefficients"]
            )
        width = len(parameter_penalties(cfg["candidate"]))
        if (
            mean.shape != (9,)
            or scale.shape != (9,)
            or beta.shape != (width,)
            or not np.isfinite(np.r_[mean, scale, beta]).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid two-scale predictor arrays")
        return cls(
            mean,
            scale,
            beta,
            cfg["candidate"],
            cfg["huber_delta_liters"],
            cfg["fit_details"],
        )


def evaluate_model(model, records):
    errors, squared, patient_predictions, visits = [], [], [], []
    for row, (times, _) in zip(records, observed_targets(records), strict=True):
        prediction = model.predict([row], times)[0]
        target = np.asarray([r["fvc_ml"] for r in row["targets"]])
        residual = prediction - target
        errors.append(float(np.abs(residual).mean()))
        squared.append(float((residual**2).mean()))
        patient_predictions.append(
            {
                "patient_id": row["patient_id"],
                "mae_ml": errors[-1],
                "mse_ml2": squared[-1],
                "visits": len(times),
            }
        )
        visits.extend(
            {
                "patient_id": row["patient_id"],
                "week": t["week"],
                "elapsed_years": float(elapsed),
                "predicted_fvc_ml": float(value),
                "observed_fvc_ml": t["fvc_ml"],
            }
            for t, elapsed, value in zip(row["targets"], times, prediction, strict=True)
        )
    return {
        "metrics": {
            "patient_weighted_mae_ml": float(np.mean(errors)),
            "patient_weighted_rmse_ml": float(np.sqrt(np.mean(squared))),
            "patients": len(records),
            "visits": len(visits),
        },
        "patient_predictions": patient_predictions,
        "visit_predictions": visits,
    }
