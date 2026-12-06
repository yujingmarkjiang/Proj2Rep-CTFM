'Small clinical-only models for retrospective cross-cohort FVC transport.'

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURE_NAMES = (
    "baseline_fvc_liters",
    "baseline_percent_div100",
    "baseline_age_div100",
    "female",
    "ever_smoker",
)


def baseline_features(records):
    rows = []
    for record in records:
        if record.get("task", "fibrosis") != "fibrosis":
            raise ValueError("Clinical transport covers fibrosis FVC only")
        if record["baseline_sex"] not in {"Male", "Female"}:
            raise ValueError("Unsupported released sex category")
        if "baseline_ever_smoker" in record:
            ever = record["baseline_ever_smoker"]
            if ever not in (0, 1):
                raise ValueError("Ever-smoking must be the released binary indicator")
        else:
            smoking = record["baseline_smoking_status"]
            if smoking not in {"Never smoked", "Ex-smoker", "Currently smokes"}:
                raise ValueError("Ever-smoking is unavailable for this input")
            ever = int(smoking != "Never smoked")
        values = np.asarray(
            [
                float(record["baseline_fvc_ml"]) / 1000,
                float(record["baseline_percent"]) / 100,
                float(record["baseline_age"]) / 100,
                float(record["baseline_sex"] == "Female"),
                float(ever),
            ],
            dtype=np.float64,
        )
        if not np.isfinite(values).all() or (values[:3] <= 0).any():
            raise ValueError(
                "Baseline FVC, predicted percent and age must be finite positive"
            )
        rows.append(values)
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FEATURE_NAMES))


def observed_targets(records):
    """Only fitting/evaluation calls read outcomes; inference never calls this."""
    values = []
    for record in records:
        baseline = float(record["baseline_fvc_ml"])
        baseline_week = float(record["baseline_week"])
        assessment = float(record["landmark_week"])
        if (
            not np.isfinite([baseline, baseline_week, assessment]).all()
            or baseline <= 0
            or assessment < baseline_week
        ):
            raise ValueError("Invalid baseline or assessment clock")
        targets = record["targets"]
        if not targets:
            raise ValueError("Need at least one future FVC measurement")
        times, change, weeks = [], [], []
        for target in targets:
            week, fvc = float(target["week"]), float(target["fvc_ml"])
            elapsed = (week - baseline_week) / 52
            if (
                not np.isfinite([week, fvc, elapsed]).all()
                or week <= assessment
                or fvc <= 0
                or elapsed <= 0
                or not np.isclose(
                    elapsed, target["elapsed_years"], rtol=1e-10, atol=1e-10
                )
            ):
                raise ValueError("Invalid future FVC or elapsed time")
            times.append(elapsed)
            change.append((fvc - baseline) / 1000)
            weeks.append(week)
        if len(set(weeks)) != len(weeks):
            raise ValueError("Future visits must be same-week collapsed")
        values.append((np.asarray(times), np.asarray(change)))
    return values


def slope_statistics(records):
    """Sufficient statistics for equal-patient mean-visit squared FVC loss."""
    targets = observed_targets(records)
    time_weight = np.asarray([np.mean(times**2) for times, _ in targets])
    time_change = np.asarray([np.mean(times * change) for times, change in targets])
    return time_weight, time_change


def _ridge_solve(design, time_weight, time_change, alpha, device):
    import torch

    x = torch.as_tensor(design, dtype=torch.float64, device=device)
    weights = torch.as_tensor(time_weight, dtype=torch.float64, device=device)
    rhs = torch.as_tensor(time_change, dtype=torch.float64, device=device)
    penalty = torch.eye(design.shape[1], dtype=torch.float64, device=device) * alpha
    penalty[-1, -1] = 0
    coefficients = torch.linalg.solve(x.T @ (weights[:, None] * x) + penalty, x.T @ rhs)
    return coefficients.cpu().numpy()


@dataclass
class ClinicalTransportModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    family: str
    alpha: float
    huber_delta_liters: float
    fit_details: dict

    @classmethod
    def fit(
        cls, records, family="ridge", alpha=1.0, huber_delta_liters=0.2, device="cpu"
    ):
        if family not in {"ridge", "huber"} or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Require a ridge/Huber family and positive finite penalty")
        if not np.isfinite(huber_delta_liters) or huber_delta_liters <= 0:
            raise ValueError("Positive finite Huber loss constant required")
        if len(records) < 2:
            raise ValueError("At least two fitting patients required")
        values = baseline_features(records)
        mean, scale = values.mean(0), values.std(0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        design = np.column_stack(((values - mean) / scale, np.ones(len(records))))
        time_weight, time_change = slope_statistics(records)
        coefficients = _ridge_solve(design, time_weight, time_change, alpha, device)
        details = {
            "training_patients": len(records),
            "ridge_solver_device": str(device),
            "intercept_penalized": False,
            "patient_visit_weighting": "Each patient contributes the mean of their observed-visit losses",
        }
        if family == "huber":
            from scipy.optimize import minimize

            targets = observed_targets(records)
            visit_x = np.concatenate(
                [
                    row[None] * times[:, None]
                    for row, (times, _) in zip(design, targets, strict=True)
                ]
            )
            visit_y = np.concatenate([change for _, change in targets])
            visit_weights = np.concatenate(
                [np.full(len(times), 1 / len(times)) for times, _ in targets]
            )

            def objective(beta):
                residual = visit_x @ beta - visit_y
                clipped = np.clip(residual, -huber_delta_liters, huber_delta_liters)
                loss = np.where(
                    np.abs(residual) <= huber_delta_liters,
                    0.5 * residual**2,
                    huber_delta_liters * (np.abs(residual) - 0.5 * huber_delta_liters),
                )
                gradient = visit_x.T @ (visit_weights * clipped)
                gradient[:-1] += alpha * beta[:-1]
                return float(
                    visit_weights @ loss + 0.5 * alpha * (beta[:-1] @ beta[:-1])
                ), gradient

            result = minimize(
                objective,
                coefficients,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 10000, "ftol": 1e-12, "gtol": 1e-8},
            )
            if not result.success or not np.isfinite(result.x).all():
                raise ValueError(f"Huber solver did not converge: {result.message}")
            coefficients = result.x
            details.update(
                robust_solver="scipy L-BFGS-B analytic gradient",
                robust_iterations=int(result.nit),
                robust_final_gradient_norm=float(np.linalg.norm(result.jac)),
                robust_objective=float(result.fun),
            )
        if not np.isfinite(coefficients).all():
            raise ValueError("Nonfinite fitted clinical coefficients")
        return cls(
            mean,
            scale,
            coefficients,
            family,
            float(alpha),
            float(huber_delta_liters),
            details,
        )

    def slopes(self, records):
        values = baseline_features(records)
        design = np.column_stack(
            ((values - self.mean) / self.scale, np.ones(len(records)))
        )
        return design @ self.coefficients

    def predict(self, records, elapsed_years):
        times = np.asarray(elapsed_years, dtype=np.float64)
        if times.ndim == 1:
            times = np.broadcast_to(times[None], (len(records), len(times)))
        if (
            times.ndim != 2
            or times.shape[0] != len(records)
            or not np.isfinite(times).all()
            or (times < 0).any()
        ):
            raise ValueError("Need finite nonnegative elapsed years for each patient")
        baseline = baseline_features(records)[:, 0] * 1000
        return baseline[:, None] + 1000 * self.slopes(records)[:, None] * times

    def save(self, directory, provenance=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "clinical_model.npz",
            mean=self.mean,
            scale=self.scale,
            coefficients=self.coefficients,
        )
        metadata = {
            "model_type": "harmonized_clinical_fvc_transport_v1",
            "feature_names": list(FEATURE_NAMES),
            "family": self.family,
            "alpha": self.alpha,
            "huber_delta_liters": self.huber_delta_liters,
            "fit_details": self.fit_details,
            "provenance": provenance or {},
            "frozen_pretrained_model_outputs_used": False,
            "clinical_validation_established": False,
            "state_sha256": hashlib.sha256(
                (directory / "clinical_model.npz").read_bytes()
            ).hexdigest(),
        }
        (directory / "model_config.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        cfg = json.loads((directory / "model_config.json").read_text())
        if cfg["model_type"] != "harmonized_clinical_fvc_transport_v1" or cfg[
            "feature_names"
        ] != list(FEATURE_NAMES):
            raise ValueError("Clinical transport model type or feature order changed")
        if (
            cfg.get("state_sha256")
            != hashlib.sha256(
                (directory / "clinical_model.npz").read_bytes()
            ).hexdigest()
        ):
            raise ValueError("Clinical transport fitted state changed")
        with np.load(directory / "clinical_model.npz", allow_pickle=False) as data:
            mean, scale, coef = (
                np.asarray(data[name], dtype=np.float64)
                for name in ["mean", "scale", "coefficients"]
            )
        if (
            mean.shape != (5,)
            or scale.shape != (5,)
            or coef.shape != (6,)
            or not np.isfinite(np.r_[mean, scale, coef]).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid clinical transport state")
        return cls(
            mean,
            scale,
            coef,
            cfg["family"],
            cfg["alpha"],
            cfg["huber_delta_liters"],
            cfg["fit_details"],
        )


def evaluate_slopes(records, slopes):
    """Report patient-weighted outcomes and retain each visit for transparent replay."""
    slopes = np.asarray(slopes, dtype=np.float64)
    if slopes.shape != (len(records),) or not np.isfinite(slopes).all():
        raise ValueError("One finite annual slope per patient required")
    patients, visits = [], []
    for record, slope, (times, change) in zip(
        records, slopes, observed_targets(records), strict=True
    ):
        errors = 1000 * (times * slope - change)
        patients.append(
            {
                "patient_id": record["patient_id"],
                "visits": len(times),
                "mae_ml": float(np.abs(errors).mean()),
                "mse_ml2": float((errors**2).mean()),
                "bias_ml": float(errors.mean()),
                "annual_slope_ml": float(slope * 1000),
            }
        )
        for target, elapsed, error in zip(
            record["targets"], times, errors, strict=True
        ):
            visits.append(
                {
                    "patient_id": record["patient_id"],
                    "week": float(target["week"]),
                    "elapsed_years": float(elapsed),
                    "observed_fvc_ml": float(target["fvc_ml"]),
                    "predicted_fvc_ml": float(target["fvc_ml"] + error),
                    "error_ml": float(error),
                }
            )
    return {
        "metrics": {
            "patients": len(records),
            "visits": len(visits),
            "patient_weighted_mae_ml": float(np.mean([r["mae_ml"] for r in patients])),
            "patient_weighted_rmse_ml": float(
                np.sqrt(np.mean([r["mse_ml2"] for r in patients]))
            ),
            "patient_weighted_bias_ml": float(
                np.mean([r["bias_ml"] for r in patients])
            ),
        },
        "patient_predictions": patients,
        "visit_predictions": visits,
    }
