"""Patient-level uncertainty and decision summaries for the shared research model."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def simultaneous_radius(patient_absolute_errors, coverage=0.90):
    'Split-conformal radius using one maximum-error score per patient.'
    if not 0 < coverage < 1:
        raise ValueError("Coverage must lie strictly between zero and one")
    if not patient_absolute_errors:
        raise ValueError("Independent calibration patients are required")
    scores = []
    for errors in patient_absolute_errors:
        values = np.asarray(errors, dtype=float)
        if (
            values.ndim != 1
            or not len(values)
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Each patient needs finite nonnegative absolute errors")
        scores.append(float(values.max()))
    rank = math.ceil((len(scores) + 1) * coverage)
    
    radius = float(sorted(scores)[rank - 1]) if rank <= len(scores) else None
    return {
        "coverage": coverage,
        "calibration_patients": len(scores),
        "order_statistic": rank,
        "radius_ml": radius,
        "score": "maximum absolute observed-visit error per patient",
        "scope": "simultaneous coverage for the declared observed-visit trajectory, assuming exchangeability; no shift guarantee",
    }


def fibrosis_summary(records, slopes, radius_ml=None):
    if len(records) != len(slopes) or not records:
        raise ValueError("Need one predicted slope per patient")
    patient_mae, patient_mse, scores, visit_covered, patient_covered = (
        [],
        [],
        [],
        [],
        [],
    )
    visits = []
    for record, slope in zip(records, slopes, strict=True):
        slope = float(slope)
        if not np.isfinite(slope):
            raise ValueError("Nonfinite predicted slope")
        errors = []
        for target in record["targets"]:
            if (
                not np.isfinite(
                    [target["week"], target["elapsed_years"], target["fvc_ml"]]
                ).all()
                or target["fvc_ml"] <= 0
            ):
                raise ValueError(
                    "Finite positive FVC targets and finite follow-up times required"
                )
            if "baseline_week" in record and (
                target["week"] <= record["landmark_week"]
                or not np.isclose(
                    target["elapsed_years"],
                    (target["week"] - record["baseline_week"]) / 52,
                )
            ):
                raise ValueError(
                    "Follow-up target timing disagrees with baseline/assessment"
                )
            prediction = (
                record["baseline_fvc_ml"] + target["elapsed_years"] * slope * 1000
            )
            error = prediction - target["fvc_ml"]
            errors.append(abs(error))
            row = {
                "patient_id": record["patient_id"],
                "week": target["week"],
                "target_fvc_ml": target["fvc_ml"],
                "mean_fvc_ml": prediction,
            }
            if radius_ml is not None:
                row.update(
                    lower_ml=prediction - radius_ml, upper_ml=prediction + radius_ml
                )
            visits.append(row)
        if not errors:
            raise ValueError("Empty patient follow-up")
        patient_mae.append(float(np.mean(errors)))
        patient_mse.append(float(np.mean(np.square(errors))))
        scores.append(errors)
        if radius_ml is not None:
            visit_covered.append(float(np.mean(np.asarray(errors) <= radius_ml)))
            patient_covered.append(max(errors) <= radius_ml)
    metrics = {
        "patients": len(records),
        "visits": len(visits),
        "patient_weighted_mae_ml": float(np.mean(patient_mae)),
        "patient_weighted_rmse_ml": float(np.sqrt(np.mean(patient_mse))),
    }
    if radius_ml is not None:
        metrics.update(
            patient_simultaneous_coverage=float(np.mean(patient_covered)),
            patient_weighted_visit_coverage=float(np.mean(visit_covered)),
            interval_width_ml=2 * radius_ml,
        )
    return metrics, scores, visits


def decline_assessment(
    baseline_fvc_ml, predicted_fvc_ml, residual_sd_ml, radius_ml=None
):
    """Explicit research endpoint, separate from a clinical PPF diagnosis."""
    if (
        not np.isfinite([baseline_fvc_ml, predicted_fvc_ml, residual_sd_ml]).all()
        or baseline_fvc_ml <= 0
        or residual_sd_ml <= 0
    ):
        raise ValueError("Positive baseline/SD and finite forecast required")
    threshold = 0.90 * baseline_fvc_ml
    probability = NormalDist(predicted_fvc_ml, residual_sd_ml).cdf(threshold)
    out = {
        "endpoint": "single future measured FVC at least 10% below reference FVC",
        "threshold_fvc_ml": threshold,
        "gaussian_probability_uncalibrated": probability,
        "interpretation": "research monitoring estimate; not a PPF diagnosis or treatment recommendation",
    }
    if radius_ml is not None:
        out["interval_relation_to_threshold"] = (
            "entirely_below"
            if predicted_fvc_ml + radius_ml <= threshold
            else "entirely_above"
            if predicted_fvc_ml - radius_ml > threshold
            else "overlaps"
        )
    return out


def bootstrap_patient_difference(first, second, seed=20261116, resamples=2000):
    """Conditional paired patient bootstrap; does not repeat model selection."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.shape != second.shape:
        raise ValueError("Paired patient scores must have matching shapes")
    difference = first - second
    if difference.ndim != 1 or not len(difference) or not np.isfinite(difference).all():
        raise ValueError("Paired finite patient scores required")
    rng = np.random.default_rng(seed)
    means = difference[
        rng.integers(len(difference), size=(resamples, len(difference)))
    ].mean(1)
    return {
        "mean_difference": float(difference.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "scope": "paired patient bootstrap conditional on fitted models and selected checkpoint",
    }
