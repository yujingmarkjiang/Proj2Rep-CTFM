'Time-ordered FVC updating with training-only Gaussian trajectory variation.'

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def latent_covariance(first, second, parameters):
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (
        first.ndim != 1
        or second.ndim != 1
        or not np.isfinite(np.r_[first, second]).all()
        or (first < 0).any()
        or (second < 0).any()
    ):
        raise ValueError("Times must be finite, nonnegative one-dimensional years")
    a, b = first[:, None], second[None]
    lower, upper = np.minimum(a, b), np.maximum(a, b)
    covariance = (
        parameters["baseline_sd_ml"] ** 2
        + parameters["slope_sd_ml_year"] ** 2 * a * b
        + parameters["diffusion_sd_ml_year_1_5"] ** 2
        * lower**2
        * (3 * upper - lower)
        / 6
    )
    
    return covariance * ((a > 0) & (b > 0))


def validate_parameters(parameters):
    names = [
        "baseline_sd_ml",
        "slope_sd_ml_year",
        "diffusion_sd_ml_year_1_5",
        "measurement_sd_ml",
    ]
    if set(parameters) != set(names):
        raise ValueError("Unexpected monitoring parameter set")
    values = np.asarray([parameters[k] for k in names], float)
    if not np.isfinite(values).all() or (values < 0).any() or values[-1] <= 0:
        raise ValueError(
            "Finite nonnegative trajectory SDs and positive measurement SD required"
        )


def fit_monitor(records, out_of_fold_slopes, grid, device="cuda:2"):
    """Fit equal-patient mean Gaussian NLL using only supplied training outcomes."""
    import torch

    slopes = np.asarray(out_of_fold_slopes, float)
    if slopes.shape != (len(records),) or not np.isfinite(slopes).all():
        raise ValueError(
            "One finite held-out-fold prior slope per training patient required"
        )
    names = tuple(grid)
    candidates = [
        dict(zip(names, map(float, values), strict=True))
        for values in itertools.product(*(grid[k] for k in names))
    ]
    for candidate in candidates:
        validate_parameters(candidate)
    counts = [len(r["targets"]) for r in records]
    if not records or min(counts) < 1:
        raise ValueError("Every fitting patient needs future measurements")
    n, width = len(records), max(counts)
    mask = np.arange(width)[None] < np.asarray(counts)[:, None]
    times, residuals = np.zeros((n, width)), np.zeros((n, width))
    for i, (record, slope) in enumerate(zip(records, slopes, strict=True)):
        baseline, base_week, assessment = (
            float(record[k])
            for k in ["baseline_fvc_ml", "baseline_week", "landmark_week"]
        )
        weeks = np.asarray([t["week"] for t in record["targets"]], float)
        fvc = np.asarray([t["fvc_ml"] for t in record["targets"]], float)
        if (
            not np.isfinite(np.r_[baseline, base_week, assessment, weeks, fvc]).all()
            or baseline <= 0
            or (fvc <= 0).any()
            or (weeks <= assessment).any()
            or (weeks <= base_week).any()
            or len(set(weeks)) != len(weeks)
        ):
            raise ValueError("Invalid fitting observations or baseline clock")
        elapsed = (weeks - base_week) / 52
        for target, value in zip(record["targets"], elapsed, strict=True):
            if not np.isclose(target["elapsed_years"], value, rtol=1e-10, atol=1e-10):
                raise ValueError("Stored future clock disagrees with baseline")
        times[i, : counts[i]] = elapsed
        residuals[i, : counts[i]] = fvc - baseline - 1000 * slope * elapsed
    kernels = []
    for candidate in candidates:
        patients = []
        for i in range(n):
            covariance = latent_covariance(times[i], times[i], candidate)
            covariance *= mask[i, :, None] & mask[i, None, :]
            covariance += np.diag(
                np.where(mask[i], candidate["measurement_sd_ml"] ** 2, 1.0)
            )
            patients.append(covariance)
        kernels.append(patients)
    matrices = torch.as_tensor(np.asarray(kernels), dtype=torch.float64, device=device)
    errors = torch.as_tensor(residuals, dtype=torch.float64, device=device)[
        None, :, :, None
    ]
    with torch.no_grad():
        cholesky = torch.linalg.cholesky(matrices)
        solved = torch.cholesky_solve(
            errors.expand(len(candidates), -1, -1, -1), cholesky
        )
        quadratic = (errors * solved).sum((-1, -2))
        logdet = 2 * torch.log(cholesky.diagonal(dim1=-2, dim2=-1)).sum(-1)
        count = torch.as_tensor(counts, dtype=torch.float64, device=device)
        scores = (
            (0.5 * (quadratic + logdet + count * np.log(2 * np.pi)) / count)
            .mean(1)
            .cpu()
            .numpy()
        )
    best = int(np.argmin(scores))
    return TrajectoryMonitor(candidates[best]), {
        "selected_index": best,
        "selected_parameters": candidates[best],
        "equal_patient_mean_per_visit_NLL": float(scores[best]),
        "candidates": [
            {"parameters": p, "training_NLL": float(s)}
            for p, s in zip(candidates, scores, strict=True)
        ],
        "training_patients": n,
        "training_observations": sum(counts),
        "fit_device": str(device),
        "hyperparameters_from_validation": False,
    }


class TrajectoryMonitor:
    def __init__(self, parameters):
        validate_parameters(parameters)
        self.parameters = {k: float(v) for k, v in parameters.items()}

    def predict(self, record, prior_slope_1000ml, observations, weeks, assessment_week):
        """Condition only on explicitly available observations at the assessment."""
        baseline, base_week, initial_assessment = (
            float(record[k])
            for k in ["baseline_fvc_ml", "baseline_week", "landmark_week"]
        )
        assessment, slope = float(assessment_week), float(prior_slope_1000ml)
        requested = np.asarray(weeks, float)
        if (
            not np.isfinite(
                [baseline, base_week, initial_assessment, assessment, slope]
            ).all()
            or baseline <= 0
            or assessment < max(initial_assessment, base_week)
            or requested.ndim != 1
            or not len(requested)
            or not np.isfinite(requested).all()
            or (requested <= assessment).any()
        ):
            raise ValueError(
                "Forecasts must follow the finite current assessment clock"
            )
        ordered = sorted(observations, key=lambda r: r["week"])
        known_weeks = np.asarray([r["week"] for r in ordered], float)
        known_fvc = np.asarray([r["fvc_ml"] for r in ordered], float)
        if (
            not np.isfinite(np.r_[known_weeks, known_fvc]).all()
            or (known_fvc <= 0).any()
            or (known_weeks <= max(base_week, initial_assessment)).any()
            or (known_weeks > assessment).any()
            or len(set(known_weeks)) != len(known_weeks)
        ):
            raise ValueError(
                "Updates must be unique, after the original assessment and available by the current assessment"
            )
        times, known_times = (
            (requested - base_week) / 52,
            (known_weeks - base_week) / 52,
        )
        mean = baseline + 1000 * slope * times
        covariance = latent_covariance(times, times, self.parameters)
        if len(ordered):
            from scipy.linalg import cho_factor, cho_solve

            observed_covariance = latent_covariance(
                known_times, known_times, self.parameters
            )
            observed_covariance += (
                np.eye(len(ordered)) * self.parameters["measurement_sd_ml"] ** 2
            )
            cross = latent_covariance(times, known_times, self.parameters)
            cholesky = cho_factor(observed_covariance, lower=True, check_finite=True)
            residual = known_fvc - baseline - 1000 * slope * known_times
            mean += cross @ cho_solve(cholesky, residual)
            covariance -= cross @ cho_solve(cholesky, cross.T)
        observation_variance = (
            np.maximum(np.diag(covariance), 0)
            + self.parameters["measurement_sd_ml"] ** 2
        )
        half_width = 1.6448536269514722 * np.sqrt(observation_variance)
        return {
            "week": requested.tolist(),
            "mean_fvc_ml": mean.tolist(),
            "model_based_lower_90_ml": (mean - half_width).tolist(),
            "model_based_upper_90_ml": (mean + half_width).tolist(),
            "observations_used": len(ordered),
            "assessment_week": assessment,
            "uncertainty_status": "Pointwise Gaussian model-based observation bands; clinical coverage unestablished",
        }

    def save(self, directory, provenance=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = directory / "noise_model.json"
        state.write_text(json.dumps(self.parameters, indent=2, allow_nan=False) + "\n")
        config = {
            "model_type": "training_only_sequential_FVC_monitor_v1",
            "noise_state_sha256": hashlib.sha256(state.read_bytes()).hexdigest(),
            "provenance": provenance or {},
            "clinical_coverage_established": False,
        }
        (directory / "model_config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "model_config.json").read_text())
        state = directory / "noise_model.json"
        if (
            config.get("model_type") != "training_only_sequential_FVC_monitor_v1"
            or config["noise_state_sha256"]
            != hashlib.sha256(state.read_bytes()).hexdigest()
        ):
            raise ValueError("Monitoring model type or fitted parameters changed")
        return cls(json.loads(state.read_text()))
