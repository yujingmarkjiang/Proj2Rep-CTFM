'Diagnostics of frozen continuous FVC forecasts, without updating forecasts.'

from __future__ import annotations

from collections import Counter

import numpy as np

DEFAULT_PREDICTION_BIN_EDGES_ML = (1000, 2000, 3000, 4000, 5000)
MINIMUM_CI_PATIENTS = 20
MINIMUM_BOOTSTRAP_REPETITIONS = 200


def _numeric_vector(values, name):
    if np.ma.isMaskedArray(values):
        raise ValueError(f"{name}: resolve missing measurements before diagnostics")
    original = np.asarray(values)
    if original.ndim != 1 or original.dtype.kind not in "iuf":
        raise ValueError(f"{name}: use a one-dimensional numeric vector")
    if any(isinstance(x, (bool, np.bool_)) for x in values):
        raise ValueError(f"{name}: booleans are not measurements")
    array = original.astype(np.float64, copy=True)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name}: measurements must be nonempty and finite")
    return array


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name}: use an integer")
    if value < minimum:
        raise ValueError(f"{name}: must be at least {minimum}")
    return int(value)


def _linear_fit(actual, predicted):
    """Observed ~ intercept + slope * frozen prediction, for description only."""
    result = {
        "equation": "observed_fvc_ml = intercept_ml + slope * predicted_fvc_ml",
        "intercept_ml": None,
        "slope": None,
        "residual_sd_around_line_ml": None,
        "status": "insufficient_patients",
        "ideal_intercept_ml": 0.0,
        "ideal_slope": 1.0,
    }
    if len(actual) < 3:
        return result
    mean_x, mean_y = predicted.mean(), actual.mean()
    dx, dy = predicted - mean_x, actual - mean_y
    spread = float(np.ptp(predicted))
    resolution = 64 * np.finfo(float).eps * max(float(np.max(np.abs(predicted))), 1.0)
    if spread <= resolution:
        result["status"] = "constant_or_numerically_indistinguishable_predictions"
        return result
    
    scaled_x = dx / np.max(np.abs(dx))
    slope = float((scaled_x @ dy) / (scaled_x @ scaled_x) / np.max(np.abs(dx)))
    intercept = float(mean_y - slope * mean_x)
    residual = dy - slope * dx
    result.update(
        intercept_ml=intercept,
        slope=slope,
        residual_sd_around_line_ml=float(
            np.sqrt(residual @ residual / (len(actual) - 2))
        ),
        status="estimated_descriptive_line_only",
    )
    return result


def _point_metrics(actual, predicted):
    residual = predicted - actual
    return {
        "patients": len(actual),
        "mean_observed_fvc_ml": float(actual.mean()),
        "mean_predicted_fvc_ml": float(predicted.mean()),
        "mean_prediction_minus_observed_ml": float(residual.mean()),
        "calibration_in_the_large_observed_minus_predicted_ml": float(-residual.mean()),
        "mae_ml": float(np.abs(residual).mean()),
        "rmse_ml": float(np.sqrt(np.mean(residual**2))),
        "median_prediction_minus_observed_ml": float(np.median(residual)),
        "residual_q1_ml": float(np.quantile(residual, 0.25)),
        "residual_q3_ml": float(np.quantile(residual, 0.75)),
        "absolute_error_p90_ml": float(np.quantile(np.abs(residual), 0.9)),
        "ols_observed_on_predicted": _linear_fit(actual, predicted),
    }


def _bins(actual, predicted, edges):
    """Fixed prediction bins, lower inclusive/upper exclusive, with open tails."""
    membership = np.searchsorted(edges, predicted, side="right")
    bins = []
    for i in range(len(edges) + 1):
        mask = membership == i
        row = {
            "lower_inclusive_ml": float(edges[i - 1]) if i else None,
            "upper_exclusive_ml": float(edges[i]) if i < len(edges) else None,
            "patients": int(mask.sum()),
            "mean_predicted_fvc_ml": None,
            "mean_observed_fvc_ml": None,
            "mean_prediction_minus_observed_ml": None,
            "mae_ml": None,
        }
        if mask.any():
            error = predicted[mask] - actual[mask]
            row.update(
                mean_predicted_fvc_ml=float(predicted[mask].mean()),
                mean_observed_fvc_ml=float(actual[mask].mean()),
                mean_prediction_minus_observed_ml=float(error.mean()),
                mae_ml=float(np.abs(error).mean()),
            )
        bins.append(row)
    return bins


def _bootstrap(actual, predicted, groups, seed, repetitions, minimum_ci_patients):
    metric_names = (
        "mean_prediction_minus_observed_ml",
        "mae_ml",
        "rmse_ml",
        "ols_intercept_ml",
        "ols_slope",
    )
    result = {
        "method": "Percentile patient bootstrap within fixed sites at original site sizes",
        "confidence_level": 0.95,
        "seed": seed,
        "requested_repetitions": repetitions,
        "completed_repetitions": 0,
        "minimum_ci_patients": minimum_ci_patients,
        "singleton_sites": sum(len(g) == 1 for g in groups),
        "status": "not_run",
        "suppression_reasons": [],
        "intervals": {name: None for name in metric_names},
        "valid_OLS_repetitions": 0,
        "OLS_intervals_status": "not_estimated",
        "minimum_valid_OLS_fraction": 0.95,
        "target": "Observed fixed-site patient mixture; not transport to new hospitals",
        "interpretation": "Intervals concern evaluation statistics, not individual prediction intervals",
    }
    reasons = result["suppression_reasons"]
    if repetitions == 0:
        reasons.append("bootstrap_disabled")
    if len(actual) < minimum_ci_patients:
        reasons.append("too_few_patients_for_prespecified_engineering_guard")
    if result["singleton_sites"]:
        reasons.append("within_site_variation_unidentified_for_singleton_site")
    if reasons:
        result["status"] = "intervals_suppressed"
        return result
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in metric_names}
    for _ in range(repetitions):
        index = np.concatenate(
            [rng.choice(group, len(group), replace=True) for group in groups]
        )
        a, p = actual[index], predicted[index]
        residual = p - a
        draws["mean_prediction_minus_observed_ml"].append(float(residual.mean()))
        draws["mae_ml"].append(float(np.abs(residual).mean()))
        draws["rmse_ml"].append(float(np.sqrt(np.mean(residual**2))))
        fit = _linear_fit(a, p)
        if fit["slope"] is not None:
            draws["ols_intercept_ml"].append(fit["intercept_ml"])
            draws["ols_slope"].append(fit["slope"])
    for name in metric_names[:3]:
        result["intervals"][name] = np.quantile(draws[name], [0.025, 0.975]).tolist()
    valid = len(draws["ols_slope"])
    result["valid_OLS_repetitions"] = valid
    point_estimable = _linear_fit(actual, predicted)["slope"] is not None
    if point_estimable and valid / repetitions >= result["minimum_valid_OLS_fraction"]:
        for name in metric_names[3:]:
            result["intervals"][name] = np.quantile(
                draws[name], [0.025, 0.975]
            ).tolist()
        result["OLS_intervals_status"] = "estimated; inspect valid repetition count"
    else:
        result["OLS_intervals_status"] = (
            "suppressed_nonidentifiable_or_too_many_degenerate_resamples"
        )
    result.update(
        status="estimated_descriptive_uncertainty", completed_repetitions=repetitions
    )
    return result


def continuous_fvc_diagnostics(
    actual_ml,
    predicted_ml,
    sites=None,
    *,
    seed=20261115,
    repetitions=2000,
    minimum_ci_patients=MINIMUM_CI_PATIENTS,
    prediction_bin_edges_ml=DEFAULT_PREDICTION_BIN_EDGES_ML,
):
    'Return JSON-safe diagnostics for one frozen forecast per independent patient.'
    actual = _numeric_vector(actual_ml, "actual_ml")
    predicted = _numeric_vector(predicted_ml, "predicted_ml")
    if actual.shape != predicted.shape or (actual <= 0).any():
        raise ValueError("Need matched predictions and positive measured FVC values")
    seed = _integer(seed, "seed", 0)
    repetitions = _integer(repetitions, "repetitions", 0)
    if 0 < repetitions < MINIMUM_BOOTSTRAP_REPETITIONS:
        raise ValueError("Use zero or at least 200 bootstrap repetitions")
    minimum_ci_patients = _integer(
        minimum_ci_patients, "minimum_ci_patients", MINIMUM_CI_PATIENTS
    )
    edges = _numeric_vector(prediction_bin_edges_ml, "prediction_bin_edges_ml")
    if not (np.diff(edges) > 0).all():
        raise ValueError("Prediction bin edges must be finite and strictly increasing")
    if sites is None:
        site_values = np.full(len(actual), "not_supplied", dtype=object)
    else:
        site_values = np.asarray(sites, dtype=object)
        if site_values.shape != actual.shape or any(
            not isinstance(value, str) or not value.strip() for value in site_values
        ):
            raise ValueError("Sites must be aligned nonempty string identifiers")
    site_labels = sorted(set(site_values))
    groups = [np.flatnonzero(site_values == label) for label in site_labels]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            point = _point_metrics(actual, predicted)
            result = {
                "format_version": 2,
                "diagnostic_only": True,
                "forecasts_recalibrated": False,
                "unit_of_analysis": "One matched row per patient; caller verifies unique identities",
                "point": point,
                "residual_pattern": {
                    "residual_definition": "predicted minus observed FVC in mL; positive means overprediction",
                    "fixed_prediction_bins_ml": edges.tolist(),
                    "bins": _bins(actual, predicted, edges),
                    "bins_are_descriptive_only": True,
                    "bins_are_not_a_flexible_calibration_curve": True,
                },
                "support": {
                    "prediction_range_ml": [
                        float(predicted.min()),
                        float(predicted.max()),
                    ],
                    "observed_range_ml": [float(actual.min()), float(actual.max())],
                    "unique_predictions": len(np.unique(predicted)),
                    "nonpositive_prediction_count": int((predicted <= 0).sum()),
                    "site_counts": dict(sorted(Counter(site_values.tolist()).items())),
                    "site_identifiers_supplied": sites is not None,
                    "OLS_line_interpretation_range": "Only the observed prediction range; do not extrapolate the line",
                    "training_domain_support_assessed": False,
                },
                "by_site": {
                    str(label): _point_metrics(actual[group], predicted[group])
                    for label, group in zip(site_labels, groups, strict=True)
                },
                "uncertainty": _bootstrap(
                    actual, predicted, groups, seed, repetitions, minimum_ci_patients
                ),
                "limits": [
                    "Evaluation regression only; no changes to frozen model, weights or forecasts",
                    "Accuracy and calibration conditional on supplied observed outcomes; informative missingness requires separate analysis",
                    "Linear calibration and fixed bins can miss nonlinear miscalibration",
                    "Twenty-patient CI guard is an engineering safeguard, not evidence of adequate clinical precision",
                    "Fixed-site bootstrap does not estimate variation among new hospitals or repair development-data reuse",
                ],
            }
    except FloatingPointError as error:
        raise ValueError(
            "FVC magnitudes exceed supported numerical precision"
        ) from error
    return result
