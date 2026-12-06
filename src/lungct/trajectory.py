'Time-correct Gaussian FVC state updates for research forecasting.'

from __future__ import annotations

from collections import defaultdict
from statistics import NormalDist

import numpy as np


class TrajectoryState:
    """State[FVC_mL, annual_slope_mL/year] at an explicit absolute study week."""

    def __init__(
        self,
        baseline_week,
        baseline_fvc_ml,
        prior_slope_ml_per_year,
        measurement_sd_ml,
        slope_sd_ml_per_year,
        process_noise=0,
    ):
        values = np.asarray(
            [
                baseline_week,
                baseline_fvc_ml,
                prior_slope_ml_per_year,
                measurement_sd_ml,
                slope_sd_ml_per_year,
                process_noise,
            ],
            float,
        )
        if not np.isfinite(values).all():
            raise ValueError("All initial state/noise values must be finite")
        if measurement_sd_ml <= 0 or slope_sd_ml_per_year < 0 or process_noise < 0:
            raise ValueError(
                "Measurement SD must be positive; slope SD and process noise nonnegative"
            )
        self._week = float(baseline_week)
        self._mean = np.asarray([baseline_fvc_ml, prior_slope_ml_per_year], float)
        self._covariance = np.diag(
            [float(measurement_sd_ml) ** 2, float(slope_sd_ml_per_year) ** 2]
        )
        self.measurement_sd_ml = float(measurement_sd_ml)
        self.slope_sd_ml_per_year = float(slope_sd_ml_per_year)
        self.process_noise = float(process_noise)

    @property
    def week(self):
        return self._week

    @property
    def mean(self):
        return self._mean.copy()

    @property
    def covariance(self):
        return self._covariance.copy()

    def _at(self, week):
        week = float(week)
        if not np.isfinite(week) or week < self._week:
            raise ValueError(
                "Forecast/update week must be finite and not before the current state"
            )
        dt = (week - self._week) / 52.0
        transition = np.asarray([[1.0, dt], [0.0, 1.0]])
        noise = self.process_noise * np.asarray(
            [[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]]
        )
        mean = transition @ self._mean
        covariance = transition @ self._covariance @ transition.T + noise
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("Forecast horizon produced nonfinite state moments")
        return mean, 0.5 * (covariance + covariance.T)

    def advance_to(self, week):
        mean, covariance = self._at(week)
        self._mean, self._covariance, self._week = mean, covariance, float(week)
        return self

    def observe(self, week, fvc):
        fvc = float(fvc)
        if not np.isfinite(fvc):
            raise ValueError("Observed FVC must be finite")
        self.advance_to(week)
        variance = self.measurement_sd_ml**2
        gain = self._covariance[:, 0] / (self._covariance[0, 0] + variance)
        self._mean += gain * (fvc - self._mean[0])
        identity_minus_gain_h = np.eye(2)
        identity_minus_gain_h[:, 0] -= gain
        
        posterior = (
            identity_minus_gain_h @ self._covariance @ identity_minus_gain_h.T
            + variance * np.outer(gain, gain)
        )
        self._covariance = 0.5 * (posterior + posterior.T)
        return self

    def forecast(self, weeks, interval_level=0.90):
        'Return nonmutating observation means/SDs and Gaussian intervals.'
        if not np.isfinite(interval_level) or not 0 < interval_level < 1:
            raise ValueError("interval_level must be strictly between zero and one")
        targets = np.atleast_1d(np.asarray(weeks, float))
        if targets.ndim != 1:
            raise ValueError(
                "Forecast weeks must be a scalar or one-dimensional sequence"
            )
        moments = [self._at(week) for week in targets]
        mean = np.asarray([m[0][0] for m in moments], float)
        std = np.sqrt(
            np.asarray(
                [max(0.0, m[1][0, 0]) + self.measurement_sd_ml**2 for m in moments]
            )
        )
        z = NormalDist().inv_cdf(0.5 + interval_level / 2.0)
        return {
            "weeks": targets.copy(),
            "mean": mean,
            "std": std,
            "lo": mean - z * std,
            "hi": mean + z * std,
        }


def estimate_noise(records):
    "Estimate global noise scales from the caller's training-patient records."
    groups = defaultdict(list)
    containers = set()
    for record in records:
        for key in ("split", "partition", "fold_role", "role"):
            if key in record and str(record[key]).lower() not in ("train", "training"):
                raise ValueError("Noise estimation accepts training patients only")
        patient = str(record["patient_id"])
        if "targets" in record:
            if patient in containers or patient in groups:
                raise ValueError(
                    "Duplicate/mixed patient containers in noise estimation"
                )
            containers.add(patient)
            observations = [(record["baseline_week"], record["baseline_fvc_ml"])]
            observations.extend(
                (target["week"], target["fvc_ml"]) for target in record["targets"]
            )
        else:
            if patient in containers:
                raise ValueError("Mixed patient-container and observation-row formats")
            observations = [(record["week"], record["fvc_ml"])]
        for week, fvc in observations:
            if not np.isfinite([float(week), float(fvc)]).all():
                raise ValueError("Noise fitting observations must be finite")
            groups[patient].append((float(week), float(fvc)))
    if not groups:
        raise ValueError("No training-patient observations supplied")
    slopes, fitted_ids, excluded_ids, residual_sse, residual_df = [], [], [], 0.0, 0
    for patient, points in sorted(groups.items()):
        values = np.asarray(points, float)
        years = (values[:, 0] - values[:, 0].mean()) / 52.0
        denominator = float(years @ years)
        if len(points) < 2 or denominator <= 0:
            excluded_ids.append(patient)
            continue
        outcome = values[:, 1]
        slope = float(years @ (outcome - outcome.mean()) / denominator)
        residual = outcome - outcome.mean() - slope * years
        slopes.append(slope)
        fitted_ids.append(patient)
        if len(points) > 2:
            residual_sse += float(residual @ residual)
            residual_df += len(points) - 2
    if not slopes:
        raise ValueError(
            "Need at least one training patient with two distinct observation times"
        )
    measurement_sd = (
        max(25.0, float(np.sqrt(residual_sse / residual_df))) if residual_df else 25.0
    )
    slope_sd = max(100.0, float(np.std(slopes, ddof=1))) if len(slopes) > 1 else 100.0
    return {
        "measurement_sd_ml": measurement_sd,
        "slope_sd_ml_per_year": slope_sd,
        "mean_slope_ml_per_year": float(np.mean(slopes)),
        "training_patients": len(groups),
        "fitted_patients": len(slopes),
        "training_patient_ids": fitted_ids,
        "excluded_training_patient_ids": excluded_ids,
        "residual_degrees_of_freedom": residual_df,
        "training_only_scope": "Explicit nontrain tags rejected; caller selects folds for untagged records",
        "intervals_calibrated": False,
    }
