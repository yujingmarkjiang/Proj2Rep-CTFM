'Training-reference support checks and descriptive FVC forecast changes.'

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class TrainingSupport:
    def __init__(self, names, median, scale, lower, upper, observed, reference, cutoff):
        self.names = tuple(names)
        self.median = np.asarray(median, float)
        self.scale = np.asarray(scale, float)
        self.lower = np.asarray(lower, float)
        self.upper = np.asarray(upper, float)
        self.observed = np.asarray(observed, bool)
        self.reference = np.asarray(reference, float)
        self.cutoff = float(cutoff)
        width = len(self.names)
        arrays = [self.median, self.scale, self.lower, self.upper, self.observed]
        if (
            not width
            or len(set(self.names)) != width
            or any(a.shape != (width,) for a in arrays)
            or self.reference.ndim != 2
            or self.reference.shape[1] != 2 * width
            or len(self.reference) < 2
            or not np.isfinite(self.reference).all()
            or not all(np.isfinite(a).all() for a in arrays)
            or (self.scale <= 0).any()
            or (self.lower > self.upper).any()
            or not np.isfinite(self.cutoff)
            or self.cutoff < 0
        ):
            raise ValueError("Invalid training-reference support artifact")

    @staticmethod
    def _matrix(values, width=None):
        values = np.asarray(values, float)
        if (
            values.ndim != 2
            or (width is not None and values.shape[1] != width)
            or np.isinf(values).any()
        ):
            raise ValueError("Expected a numeric matrix with NaN for missing values")
        return values

    @classmethod
    def fit(cls, values, names, distance_quantile=0.95):
        values = cls._matrix(values)
        if len(values) < 2 or values.shape[1] != len(names):
            raise ValueError("Need at least two training rows and named columns")
        if not 0 < distance_quantile <= 1:
            raise ValueError("Distance reference quantile must be in (0,1]")
        observed = np.isfinite(values).any(axis=0)
        if not observed.any():
            raise ValueError("Training support needs observed baseline values")
        width = values.shape[1]
        median, scale = np.zeros(width), np.ones(width)
        lower, upper = np.zeros(width), np.zeros(width)
        for j in np.flatnonzero(observed):
            column = values[np.isfinite(values[:, j]), j]
            median[j] = np.median(column)
            spread = np.subtract(*np.quantile(column, [0.75, 0.25]))
            scale[j] = spread if spread > 1e-8 else max(float(np.std(column)), 1.0)
            lower[j], upper[j] = column.min(), column.max()
        missing = np.isnan(values)
        z = (np.where(missing, median, values) - median) / scale
        z[:, ~observed] = 0
        reference = np.column_stack([z, missing.astype(float)])
        distances = np.sqrt(
            np.mean((reference[:, None] - reference[None]) ** 2, axis=-1)
        )
        np.fill_diagonal(distances, np.inf)
        cutoff = float(np.quantile(distances.min(axis=1), distance_quantile))
        return cls(names, median, scale, lower, upper, observed, reference, cutoff)

    def assess(self, values):
        values = self._matrix(values, len(self.names))
        missing = np.isnan(values)
        z = (np.where(missing, self.median, values) - self.median) / self.scale
        z[:, ~self.observed] = 0
        query = np.column_stack([z, missing.astype(float)])
        nearest = np.sqrt(
            np.mean((query[:, None] - self.reference[None]) ** 2, axis=-1)
        ).min(axis=1)
        reports = []
        for i, row in enumerate(values):
            range_flags = []
            unseen = []
            for j, name in enumerate(self.names):
                if missing[i, j]:
                    continue
                if not self.observed[j]:
                    unseen.append(name)
                elif row[j] < self.lower[j] or row[j] > self.upper[j]:
                    range_flags.append(
                        {
                            "feature": name,
                            "value": float(row[j]),
                            "training_min": float(self.lower[j]),
                            "training_max": float(self.upper[j]),
                        }
                    )
            all_missing = not np.isfinite(row[self.observed]).any()
            outside = bool(range_flags or unseen or nearest[i] > self.cutoff)
            reports.append(
                {
                    "status": "insufficient_baseline"
                    if all_missing
                    else "outside_training_reference"
                    if outside
                    else "within_training_reference",
                    "nearest_training_distance": float(nearest[i]),
                    "training_leave_one_out_distance_reference": self.cutoff,
                    "outside_distance_reference": bool(nearest[i] > self.cutoff),
                    "outside_observed_ranges": range_flags,
                    "missing_features": [
                        self.names[j] for j in np.flatnonzero(missing[i])
                    ],
                    "features_never_observed_in_training": unseen,
                    "interpretation": "Descriptive fitting-data reference; no calibrated reliability probability",
                }
            )
        return reports

    def save(self, path):
        payload = {
            "format_version": 1,
            "names": list(self.names),
            **{
                k: getattr(self, k).tolist()
                for k in ["median", "scale", "lower", "upper", "observed", "reference"]
            },
            "cutoff": self.cutoff,
        }
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload.pop("format_version", None) != 1:
            raise ValueError("Unsupported training support artifact")
        return cls(**payload)


def forecast_changes(baseline_fvc_ml, forecasts_ml):
    baseline = float(baseline_fvc_ml)
    values = np.asarray(forecasts_ml, float)
    if not np.isfinite(baseline) or baseline <= 0 or not np.isfinite(values).all():
        raise ValueError("Finite forecasts and a positive baseline FVC are required")
    change = values - baseline
    return {
        "change_ml": change.tolist(),
        "change_percent_of_baseline": (100 * change / baseline).tolist(),
    }
