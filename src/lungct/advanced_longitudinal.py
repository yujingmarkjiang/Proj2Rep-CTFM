'Small-cohort conditional Gaussian longitudinal models, with explicit time.'

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def clinical_features(record):
    """Baseline-only covariates; no follow-up Percent/FVC or visit counts."""
    values = np.asarray(
        [
            record["baseline_fvc_ml"] / 1000,
            record["baseline_percent"] / 100,
            record["baseline_age"] / 100,
            record["baseline_week"] / 52,
            record["landmark_week"] / 52,
            float(record["baseline_sex"] == "Female"),
            float(record["baseline_smoking_status"] == "Ex-smoker"),
            float(record["baseline_smoking_status"] == "Currently smokes"),
            float(record["baseline_smoking_status"] == "Never smoked"),
        ],
        float,
    )
    if not np.isfinite(values).all() or record["baseline_fvc_ml"] <= 0:
        raise ValueError("Baseline covariates must be finite and FVC positive")
    return values


def check_training(records):
    if not records:
        raise ValueError("Training records cannot be empty")
    identifiers = [r["patient_id"] for r in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Training patients must be unique")
    for record in records:
        for field in ("role", "split", "partition", "fold_role"):
            if field in record and record[field] not in ("train", "training"):
                raise ValueError("Only training patients may fit a model")


def fit_clinical_prior(records, penalty):
    """Patient-weighted anchored slope ridge; scaler fitted on supplied train."""
    check_training(records)
    if penalty <= 0:
        raise ValueError("Clinical ridge penalty must be positive")
    values = np.asarray([clinical_features(r) for r in records])
    mean, scale = values.mean(0), values.std(0)
    scale[scale < 1e-12] = 1
    design = np.column_stack([(values - mean) / scale, np.ones(len(values))])
    gram, rhs = penalty * np.eye(design.shape[1]), np.zeros(design.shape[1])
    for x, record in zip(design, records, strict=True):
        time = np.asarray(
            [(t["week"] - record["baseline_week"]) / 52 for t in record["targets"]]
        )
        change = np.asarray(
            [
                (t["fvc_ml"] - record["baseline_fvc_ml"]) / 1000
                for t in record["targets"]
            ]
        )
        if not len(time) or not np.isfinite(np.r_[time, change]).all():
            raise ValueError("Finite future training observations required")
        gram += np.outer(x, x) * np.mean(time**2)
        rhs += x * np.mean(time * change)
    return {
        "clinical_mean": mean.tolist(),
        "clinical_scale": scale.tolist(),
        "clinical_coefficients": np.linalg.solve(gram, rhs).tolist(),
        "clinical_penalty": float(penalty),
    }


def prior_slope(record, prior):
    transformed = (
        clinical_features(record) - np.asarray(prior["clinical_mean"])
    ) / np.asarray(prior["clinical_scale"])
    return float(np.r_[transformed, 1.0] @ prior["clinical_coefficients"] * 1000)


def latent_kernel(first, second, dynamics):
    'Conditional baseline-error, random-slope, diffusion and GP covariance.'
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (
        np.any(first < 0)
        or np.any(second < 0)
        or not np.isfinite(np.r_[first, second]).all()
    ):
        raise ValueError("Elapsed years must be finite and nonnegative")
    sigma, tau = (
        float(dynamics["measurement_sd_ml"]),
        float(dynamics["slope_sd_ml_per_year"]),
    )
    if not np.isfinite([sigma, tau]).all() or sigma <= 0 or tau < 0:
        raise ValueError("Invalid measurement/slope SD")
    kernel = sigma**2 + tau**2 * np.outer(first, second)
    q = float(dynamics.get("process_noise_ml2_per_year3", 0))
    if not np.isfinite(q) or q < 0:
        raise ValueError("Process noise cannot be negative")
    low, high = np.minimum.outer(first, second), np.maximum.outer(first, second)
    kernel += q * low**2 * (3 * high - low) / 6
    amplitude = float(dynamics.get("gp_amplitude_ml", 0))
    if not np.isfinite(amplitude) or amplitude < 0:
        raise ValueError("GP amplitude cannot be negative")
    if amplitude:
        length = float(dynamics["gp_length_years"])
        if not np.isfinite(length) or length <= 0:
            raise ValueError("GP length must be positive")

        def matern(distance):
            scaled = np.sqrt(3) * np.abs(distance) / length
            return (1 + scaled) * np.exp(-scaled)

        kernel += amplitude**2 * (
            matern(first[:, None] - second[None, :])
            - matern(first[:, None])
            - matern(second[None, :])
            + 1
        )
    return kernel


def fit_variance_components(records, prior):
    'Train-only patient-weighted conditional marginal likelihood components.'
    check_training(records)
    sufficient = []
    for record in records:
        t = np.asarray(
            [(r["week"] - record["baseline_week"]) / 52 for r in record["targets"]]
        )
        residual = (
            np.asarray([r["fvc_ml"] for r in record["targets"]])
            - record["baseline_fvc_ml"]
            - prior_slope(record, prior) * t
        )
        sufficient.append((t, residual))

    def objective(log_sd):
        sigma, tau = np.exp(log_sd)
        total = 0.0
        for t, residual in sufficient:
            cov = sigma**2 * (
                np.ones((len(t), len(t))) + np.eye(len(t))
            ) + tau**2 * np.outer(t, t)
            chol = cho_factor(cov, lower=True, check_finite=False)
            total += (
                2 * np.log(np.diag(chol[0])).sum()
                + residual @ cho_solve(chol, residual, check_finite=False)
            ) / len(t)
        return 0.5 * total / len(sufficient)

    result = minimize(
        objective,
        np.log([100, 250]),
        method="L-BFGS-B",
        bounds=[(np.log(10), np.log(1500)), (np.log(10), np.log(2500))],
    )
    sigma, tau = np.exp(result.x)
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Variance-component fit failed: {result.message}")
    return {
        "measurement_sd_ml": float(sigma),
        "slope_sd_ml_per_year": float(tau),
        "variance_fit_objective": float(result.fun),
        "variance_fit_method": "patient-weighted conditional Gaussian marginal likelihood",
        "variance_fit_training_patients": len(records),
        "intervals_calibrated": False,
    }


def forecast_joint(record, observations, weeks, artifact):
    'Forecast joint latent means/covariance using only explicit known PFTs.'
    baseline_week, baseline = (
        float(record["baseline_week"]),
        float(record["baseline_fvc_ml"]),
    )
    weeks = np.atleast_1d(np.asarray(weeks, float))
    history = sorted(observations, key=lambda row: row["week"])
    known_weeks = np.asarray([row["week"] for row in history], float)
    known = np.asarray([row["fvc_ml"] for row in history], float)
    if (
        weeks.ndim != 1
        or not len(weeks)
        or not np.isfinite(np.r_[weeks, known_weeks, known]).all()
    ):
        raise ValueError(
            "Finite one-dimensional future weeks and observations required"
        )
    if np.any(weeks < max(baseline_week, record["landmark_week"])):
        raise ValueError("Forecast cannot precede the assessment landmark")
    if len(known_weeks) and (
        np.any(known_weeks <= baseline_week)
        or len(np.unique(known_weeks)) != len(known_weeks)
        or np.any(weeks < known_weeks[-1])
    ):
        raise ValueError(
            "Updates must be unique, after baseline and no later than forecasts"
        )
    t, h = (weeks - baseline_week) / 52, (known_weeks - baseline_week) / 52
    slope = prior_slope(record, artifact)
    mean = baseline + slope * t
    covariance = latent_kernel(t, t, artifact)
    sigma2 = float(artifact["measurement_sd_ml"]) ** 2
    if len(h):
        cross = latent_kernel(t, h, artifact)
        observed = latent_kernel(h, h, artifact) + sigma2 * np.eye(len(h))
        chol = cho_factor(observed, lower=True, check_finite=False)
        mean += cross @ cho_solve(
            chol, known - baseline - slope * h, check_finite=False
        )
        covariance -= cross @ cho_solve(chol, cross.T, check_finite=False)
    covariance = 0.5 * (covariance + covariance.T)
    return {
        "weeks": weeks,
        "mean_ml": mean,
        "latent_covariance_ml2": covariance,
        "predictive_sd_ml": np.sqrt(np.maximum(0, np.diag(covariance)) + sigma2),
        "measurement_variance_ml2": sigma2,
        "intervals_calibrated": False,
    }


class LongitudinalForecaster:
    """Portable JSON-fitted model exposing target-free research inference."""

    def __init__(self, artifact):
        self.artifact = artifact

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def predict(self, record, observations, weeks):
        return forecast_joint(record, observations, weeks, self.artifact)
