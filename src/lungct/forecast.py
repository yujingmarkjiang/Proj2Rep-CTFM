'Small frozen-feature FVC forecasting components for research experiments.'

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


def _finite_numeric(values, label):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def _mean(values):
    
    values = sorted(float(value) for value in values)
    return math.fsum(values) / len(values)


def _row_indices(frame):
    labels = [
        value.item() if isinstance(value, np.generic) else value
        for value in frame.index
    ]
    return sorted(labels)


def build_landmark_rows(frame: pd.DataFrame):
    'Return ``(patient_records, exclusions)`` using baseline-only covariates.'
    required = {"Patient", "Weeks", "FVC", "Percent", "Age", "Sex", "SmokingStatus"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    if not frame.index.is_unique:
        raise ValueError("Unique source row indices are required for provenance")
    if (
        frame["Patient"].isna().any()
        or frame["Patient"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Patient identifiers must be nonempty")
    data = frame.copy(deep=True)
    data["Patient"] = data["Patient"].astype(str)
    data["Weeks"] = _finite_numeric(data["Weeks"], "Measurement weeks")
    data["FVC"] = _finite_numeric(data["FVC"], "FVC measurements")
    if (data["FVC"] <= 0).any():
        raise ValueError("FVC measurements must be positive")
    records, exclusions = [], []
    for patient, measurements in data.groupby("Patient", sort=True):
        weeks = sorted(measurements["Weeks"].unique().tolist())
        prior = [week for week in weeks if week <= 0]
        baseline_week = max(prior) if prior else min(weeks)
        landmark_week = max(0.0, baseline_week)
        baseline = measurements[measurements["Weeks"] == baseline_week]
        baseline_ages = _finite_numeric(baseline["Age"], "Baseline age")
        baseline_percent = _finite_numeric(baseline["Percent"], "Baseline Percent")
        if len(np.unique(baseline_ages)) != 1:
            raise ValueError(
                f"Conflicting baseline replicate age: {patient}, week {baseline_week}"
            )
        categories = {}
        for column in ("Sex", "SmokingStatus"):
            if baseline[column].isna().any():
                raise ValueError(f"Missing baseline {column}: {patient}")
            values = {str(value).strip() for value in baseline[column]}
            if len(values) != 1 or not next(iter(values)):
                raise ValueError(
                    f"Conflicting baseline replicate {column}: {patient}, week {baseline_week}"
                )
            categories[column] = next(iter(values))
        baseline_fvc = _mean(baseline["FVC"])
        targets = []
        for week in weeks:
            if week <= landmark_week:
                continue
            visit = measurements[measurements["Weeks"] == week]
            
            
            future_percent = pd.to_numeric(visit["Percent"], errors="coerce").to_numpy(
                dtype=float
            )
            percent_mean = (
                _mean(future_percent) if np.isfinite(future_percent).all() else None
            )
            targets.append(
                {
                    "week": float(week),
                    "fvc_ml": _mean(visit["FVC"]),
                    "elapsed_years": (float(week) - baseline_week) / 52.0,
                    "source_rows": _row_indices(visit),
                    "replicate_count": len(visit),
                    "percent_descriptive_only": percent_mean,
                }
            )
        if not targets:
            exclusions.append(
                {
                    "patient_id": patient,
                    "reason": "no_measurement_after_landmark",
                    "baseline_week": float(baseline_week),
                    "landmark_week": landmark_week,
                    "source_rows": _row_indices(measurements),
                }
            )
            continue
        records.append(
            {
                "patient_id": patient,
                "baseline_week": float(baseline_week),
                "landmark_week": landmark_week,
                "baseline_fvc_ml": baseline_fvc,
                "baseline_age": _mean(baseline_ages),
                "baseline_percent": _mean(baseline_percent),
                "baseline_sex": categories["Sex"],
                "baseline_smoking_status": categories["SmokingStatus"],
                "baseline_source_rows": _row_indices(baseline),
                "baseline_replicate_count": len(baseline),
                "raw_rows": len(measurements),
                "collapsed_visits": len(weeks),
                "targets": targets,
            }
        )
    return records, exclusions


class SlopeHead(nn.Module):
    """Predict annual FVC change in units of 1000 mL/year from fixed features."""

    def __init__(self, input_dim: int, hidden: int = 16):
        super().__init__()
        if input_dim < 1 or hidden < 1:
            raise ValueError("Positive input and hidden dimensions required")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected [batch, {self.input_dim}] fixed features")
        
        
        return self.network(features.detach()).squeeze(-1)


def forecast_fvc(slopes, baseline_fvc_ml, baseline_week, target_week):
    """Convert slopes in 1000mL/year to FVC in mL at the requested time."""
    return baseline_fvc_ml + (target_week - baseline_week) / 52.0 * 1000.0 * slopes


def patient_weighted_mse(prediction, target, patient_indices):
    """Mean of within-patient MSEs; each patient has equal total weight."""
    if (
        prediction.ndim != 1
        or target.shape != prediction.shape
        or patient_indices.shape != prediction.shape
    ):
        raise ValueError(
            "Prediction, target and patient indices must be matching vectors"
        )
    if prediction.numel() == 0:
        raise ValueError("No observations for forecast loss")
    if patient_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Patient indices must be integer tensors")
    if (
        not torch.isfinite(prediction).all().item()
        or not torch.isfinite(target).all().item()
    ):
        raise ValueError("Forecast values must be finite")
    _patients, inverse = torch.unique(patient_indices, return_inverse=True)
    squared = (prediction - target).square()
    sums = torch.zeros(len(_patients), device=prediction.device, dtype=squared.dtype)
    counts = torch.zeros_like(sums)
    sums.scatter_add_(0, inverse, squared)
    counts.scatter_add_(0, inverse, torch.ones_like(squared))
    return (sums / counts).mean()


def forecast_metrics(prediction, target, patient_ids: Sequence):
    'Return equal-patient MAE and root mean of equal-patient MSE, in mL.'
    if torch.is_tensor(prediction):
        prediction = prediction.detach().cpu().numpy()
    if torch.is_tensor(target):
        target = target.detach().cpu().numpy()
    if torch.is_tensor(patient_ids):
        patient_ids = patient_ids.detach().cpu().tolist()
    prediction = _finite_numeric(prediction, "Predictions")
    target = _finite_numeric(target, "Forecast targets")
    if (
        prediction.ndim != 1
        or target.shape != prediction.shape
        or len(patient_ids) != len(prediction)
    ):
        raise ValueError(
            "Metrics require matching prediction, target and patient vectors"
        )
    if len(prediction) == 0:
        raise ValueError("No observations for forecast metrics")
    ids = np.asarray([str(patient) for patient in patient_ids])
    per_patient = {}
    for patient in sorted(set(ids.tolist())):
        residual = prediction[ids == patient] - target[ids == patient]
        per_patient[patient] = {
            "visits": len(residual),
            "n_visits": len(residual),
            "mae_ml": float(np.abs(residual).mean()),
            "mse_ml2": float(np.square(residual).mean()),
            "mse_ml": float(
                np.square(residual).mean()
            ),  
            "rmse_ml": float(np.sqrt(np.square(residual).mean())),
        }
    rows = list(per_patient.values())
    return {
        "patients": len(rows),
        "visits": len(prediction),
        "observations": len(prediction),
        "mae_ml": float(np.mean([row["mae_ml"] for row in rows])),
        "rmse_ml": float(np.sqrt(np.mean([row["mse_ml2"] for row in rows]))),
        "mean_patient_rmse_ml": float(np.mean([row["rmse_ml"] for row in rows])),
        "weighting": "equal_patient_then_equal_visit_within_patient",
        "per_patient": per_patient,
    }
