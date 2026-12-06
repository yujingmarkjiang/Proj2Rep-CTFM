'Research monitoring summaries; no diagnosis or clinical scheduling rules.'

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class MonitoringPolicy:
    'Explicit research gates, to be locked before a validation evaluation.'

    min_lead_weeks: float = 4.0
    max_lead_weeks: float = 52.0
    max_interval_width_ml: float | None = None
    max_ct_age_weeks: float | None = None
    require_pft_quality: bool = False

    def __post_init__(self):
        if not np.isfinite([self.min_lead_weeks, self.max_lead_weeks]).all():
            raise ValueError("Horizon limits must be finite")
        if self.min_lead_weeks < 0 or self.max_lead_weeks <= self.min_lead_weeks:
            raise ValueError("Horizon limits must be nonnegative and increasing")
        for name in ("max_interval_width_ml", "max_ct_age_weeks"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite or None")


def _finite_scalar(value, name, *, positive=False, nonnegative=False):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _interval(lower, upper):
    if (lower is None) != (upper is None):
        raise ValueError("Supply both interval endpoints or neither")
    if lower is None:
        return None
    lower = _finite_scalar(lower, "Interval lower endpoint")
    upper = _finite_scalar(upper, "Interval upper endpoint")
    if lower > upper:
        raise ValueError("Interval lower endpoint exceeds upper endpoint")
    return lower, upper


def relative_fvc_decline_risk(
    mean_fvc_ml,
    observation_sd_ml,
    reference_fvc_ml,
    relative_decline=0.10,
    *,
    interval_lower_ml=None,
    interval_upper_ml=None,
    interval_method=None,
):
    'Probability of one future FVC <= (1-decline)*known reference FVC.'
    mean = _finite_scalar(mean_fvc_ml, "Forecast mean")
    sd = _finite_scalar(observation_sd_ml, "Observation SD", nonnegative=True)
    reference = _finite_scalar(reference_fvc_ml, "Reference FVC", positive=True)
    decline = _finite_scalar(relative_decline, "Relative decline")
    if not 0 < decline < 1:
        raise ValueError("Relative decline must be strictly between zero and one")
    threshold = (1.0 - decline) * reference
    probability = (
        NormalDist().cdf((threshold - mean) / sd)
        if sd > 0
        else float(mean <= threshold)
    )
    interval = _interval(interval_lower_ml, interval_upper_ml)
    relation = None
    if interval is not None:
        lower, upper = interval
        relation = (
            "entire_interval_at_or_below_threshold"
            if upper <= threshold
            else "entire_interval_above_threshold"
            if lower > threshold
            else "interval_spans_threshold"
        )
    return {
        "endpoint": "one_future_measured_fvc_at_or_below_relative_decline_threshold",
        "reference_fvc_ml": reference,
        "relative_decline_fraction": decline,
        "threshold_fvc_ml": threshold,
        "model_based_probability": float(probability),
        "probability_method": "Gaussian_observation_distribution",
        "probability_calibrated": False,
        "reference_measurement_treated_as_known": True,
        "interval_threshold_relation": relation,
        "interval_method": interval_method if interval is not None else None,
        "scope": "Single-measurement crossing only; not sustained decline, PPF diagnosis, treatment benefit, or a clinically validated risk score.",
    }


def _missing(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    if isinstance(value, (int, float, np.number)):
        return not np.isfinite(value)
    return False


def assess_forecast_support(
    *,
    forecast_week,
    as_of_week,
    policy=None,
    interval_lower_ml=None,
    interval_upper_ml=None,
    input_values=None,
    required_fields=(),
    uses_ct=False,
    ct_week=None,
    ct_quality=None,
    pft_quality=None,
):
    'Return auditable research abstention reasons and non-gating warnings.'
    policy = MonitoringPolicy() if policy is None else policy
    if not isinstance(policy, MonitoringPolicy):
        raise TypeError("policy must be a MonitoringPolicy")
    target = _finite_scalar(forecast_week, "Forecast week")
    current = _finite_scalar(as_of_week, "As-of week")
    if target < current:
        raise ValueError("Forecast week must not precede the as-of week")
    interval = _interval(interval_lower_ml, interval_upper_ml)
    flags = []

    def flag(code, reason, abstain=True, **details):
        flags.append({"code": code, "reason": reason, "abstain": abstain, **details})

    lead = target - current
    if not policy.min_lead_weeks <= lead <= policy.max_lead_weeks:
        flag(
            "outside_declared_horizon",
            "Forecast lead is outside the locked development horizon support.",
            forecast_lead_weeks=lead,
        )
    values = {} if input_values is None else input_values
    missing = [str(name) for name in required_fields if _missing(values.get(name))]
    if missing:
        flag(
            "missing_required_inputs",
            "Required model inputs are absent or nonfinite.",
            fields=missing,
        )
    if interval is None:
        flag(
            "interval_unavailable",
            "No uncertainty interval was supplied for the width check.",
            False,
        )
        if policy.max_interval_width_ml is not None:
            flag(
                "interval_width_unassessable",
                "The configured width gate cannot be checked without an interval.",
            )
    elif policy.max_interval_width_ml is not None:
        width = interval[1] - interval[0]
        if width > policy.max_interval_width_ml:
            flag(
                "interval_too_wide",
                "Forecast interval exceeds the locked research width cutoff.",
                interval_width_ml=width,
            )
    else:
        flag(
            "interval_width_gate_unconfigured",
            "No research interval-width cutoff was declared.",
            False,
        )
    if pft_quality not in (None, "not_assessed", "accepted", "unsupported"):
        raise ValueError(
            "pft_quality must be accepted, unsupported, not_assessed or None"
        )
    if pft_quality == "unsupported":
        flag("unsupported_pft_quality", "PFT quality was assessed as unsupported.")
    elif pft_quality != "accepted":
        flag(
            "pft_quality_unassessed",
            "PFT quality metadata are unavailable or unassessed.",
            policy.require_pft_quality,
        )
    ct_age = None
    if uses_ct:
        if ct_quality not in (None, "not_assessed", "accepted", "unsupported"):
            raise ValueError(
                "ct_quality must be accepted, unsupported, not_assessed or None"
            )
        if ct_quality != "accepted":
            flag(
                "unsupported_or_unassessed_ct_quality",
                "The image model requires an accepted CT quality assessment.",
            )
        if ct_week is None:
            flag(
                "missing_ct_time",
                "CT acquisition time is unavailable for the image model.",
            )
        else:
            acquired = _finite_scalar(ct_week, "CT week")
            ct_age = current - acquired
            if ct_age < 0:
                flag(
                    "future_ct_input",
                    "CT acquisition follows the prediction as-of week.",
                )
            elif (
                policy.max_ct_age_weeks is not None and ct_age > policy.max_ct_age_weeks
            ):
                flag(
                    "ct_older_than_declared_support",
                    "CT age exceeds the locked research CT-age cutoff.",
                    ct_age_weeks=ct_age,
                )
        if policy.max_ct_age_weeks is None:
            flag(
                "ct_age_gate_unconfigured",
                "No research CT-age cutoff was declared.",
                False,
            )
    abstain = any(item["abstain"] for item in flags)
    return {
        "status": "research_abstention"
        if abstain
        else "within_declared_research_support",
        "abstain": abstain,
        "forecast_lead_weeks": lead,
        "ct_age_at_as_of_weeks": ct_age,
        "flags": flags,
        "policy": asdict(policy),
        "gate_thresholds_clinically_validated": False,
        "passed_gates_establish_clinical_suitability": False,
    }


def _covariance(value, size):
    covariance = np.asarray(value, float)
    if covariance.shape != (size, size) or not np.isfinite(covariance).all():
        raise ValueError(f"Covariance must be a finite {size} by {size} matrix")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-10):
        raise ValueError("Covariance must be symmetric")
    covariance = 0.5 * (covariance + covariance.T)
    tolerance = 1e-10 * max(1.0, float(np.linalg.norm(covariance, ord=2)))
    if np.linalg.eigvalsh(covariance).min() < -tolerance:
        raise ValueError("Covariance must be positive semidefinite")
    return covariance.copy()


def _candidate_times(candidate_weeks, target_week, as_of_week):
    current = _finite_scalar(as_of_week, "As-of week")
    target = _finite_scalar(target_week, "Fixed target week")
    if target <= current:
        raise ValueError("Fixed target week must follow the as-of week")
    candidates = np.asarray(candidate_weeks, float)
    if candidates.ndim != 1 or not len(candidates) or not np.isfinite(candidates).all():
        raise ValueError(
            "Candidate weeks must be a nonempty finite one-dimensional sequence"
        )
    if (candidates <= current).any() or (candidates > target).any():
        raise ValueError(
            "Candidate measurements must follow as-of and not exceed fixed target week"
        )
    if len(np.unique(candidates)) != len(candidates):
        raise ValueError("Candidate weeks must be unique independent alternatives")
    return current, target, candidates


def candidate_measurement_information_from_joint_covariance(
    candidate_weeks,
    target_week,
    joint_latent_covariance_ml2,
    measurement_variance_ml2,
    as_of_week,
):
    'Compare one prospective PFT per alternative, without measurement values.'
    current, target, candidates = _candidate_times(
        candidate_weeks, target_week, as_of_week
    )
    covariance = _covariance(joint_latent_covariance_ml2, len(candidates) + 1)
    noise = _finite_scalar(
        measurement_variance_ml2, "Measurement variance", positive=True
    )
    prior = max(0.0, float(covariance[-1, -1]))
    rows = []
    for index, week in enumerate(candidates):
        candidate_variance = max(0.0, float(covariance[index, index]))
        reduction = float(covariance[index, -1] ** 2 / (candidate_variance + noise))
        
        after = max(0.0, prior - reduction)
        reduction = prior - after
        rows.append(
            {
                "candidate_week": float(week),
                "delay_from_as_of_weeks": float(week - current),
                "target_latent_variance_before_ml2": prior,
                "expected_target_latent_variance_after_ml2": after,
                "expected_variance_reduction_ml2": reduction,
                "expected_latent_variance_reduction_fraction": reduction / prior
                if prior > 0
                else 0.0,
                "target_independent_observation_variance_before_ml2": prior + noise,
                "expected_target_independent_observation_variance_after_ml2": after
                + noise,
                "expected_observation_variance_reduction_fraction": reduction
                / (prior + noise),
            }
        )
    ranking = sorted(
        rows,
        key=lambda row: (
            -row["expected_variance_reduction_ml2"],
            row["candidate_week"],
        ),
    )
    return {
        "status": "candidate_measurement_schedule_analysis",
        "as_of_week": current,
        "fixed_target_week": target,
        "candidates": rows,
        "candidate_weeks_ranked_by_expected_variance_reduction": [
            row["candidate_week"] for row in ranking
        ],
        "hypothetical_measurements_per_alternative": 1,
        "future_measurement_values_used": False,
        "measurement_variance_ml2": noise,
        "parameter_estimation_uncertainty_included": False,
        "scope": "Research information analysis, not a medical follow-up recommendation. Later measurements may rank higher because they are nearer the fixed target. Urgency, costs, patient burden and treatment effects are not modeled.",
    }


def _transition(weeks):
    years = weeks / 52.0
    return np.asarray([[1.0, years], [0.0, 1.0]])


def _propagate(covariance, weeks, process_noise):
    years = weeks / 52.0
    transition = _transition(weeks)
    noise = process_noise * np.asarray(
        [[years**3 / 3.0, years**2 / 2.0], [years**2 / 2.0, years]]
    )
    result = transition @ covariance @ transition.T + noise
    return 0.5 * (result + result.T)


def candidate_measurement_information(
    covariance,
    state_week,
    measurement_sd_ml,
    candidate_weeks,
    target_week,
    process_noise=0.0,
):
    'Prospective information analysis for an FVC/annual-slope Kalman state.'
    current, target, candidates = _candidate_times(
        candidate_weeks, target_week, state_week
    )
    covariance = _covariance(covariance, 2)
    sd = _finite_scalar(measurement_sd_ml, "Measurement SD", positive=True)
    process_noise = _finite_scalar(process_noise, "Process noise", nonnegative=True)
    weeks = np.concatenate((candidates, [target]))
    joint = np.zeros((len(weeks), len(weeks)))
    for first, week_first in enumerate(weeks):
        for second in range(first, len(weeks)):
            week_second = weeks[second]
            earlier, later = min(week_first, week_second), max(week_first, week_second)
            early_covariance = _propagate(covariance, earlier - current, process_noise)
            cross_covariance = early_covariance @ _transition(later - earlier).T
            joint[first, second] = joint[second, first] = cross_covariance[0, 0]
    result = candidate_measurement_information_from_joint_covariance(
        candidates, target, joint, sd**2, current
    )
    result["covariance_model"] = "FVC_annual_slope_white_acceleration_Kalman_state"
    result["process_noise"] = process_noise
    for row in result["candidates"]:
        candidate_covariance = _propagate(
            covariance, row["candidate_week"] - current, process_noise
        )
        gain = candidate_covariance[:, 0] / (candidate_covariance[0, 0] + sd**2)
        identity_minus_gain_h = np.eye(2)
        identity_minus_gain_h[:, 0] -= gain
        posterior = (
            identity_minus_gain_h @ candidate_covariance @ identity_minus_gain_h.T
            + sd** 2 * np.outer(gain, gain)
        )
        posterior = 0.5 * (posterior + posterior.T)
        after_target = _propagate(
            posterior, target - row["candidate_week"], process_noise
        )
        if not np.isclose(
            after_target[0, 0],
            row["expected_target_latent_variance_after_ml2"],
            rtol=1e-8,
            atol=1e-7,
        ):
            raise RuntimeError("Joint conditioning and Kalman propagation disagree")
        row["expected_posterior_state_covariance_at_candidate"] = posterior.tolist()
        row["expected_posterior_state_covariance_at_target"] = after_target.tolist()
    return result


def build_monitoring_report(
    reference_fvc_ml,
    as_of_week,
    forecasts,
    *,
    policy=None,
    relative_decline=0.10,
    support_context=None,
):
    'Compose risk/support rows without fitting, labels, or future outcomes.'
    current = _finite_scalar(as_of_week, "As-of week")
    rows = []
    context = {} if support_context is None else dict(support_context)
    if any(
        name in context
        for name in (
            "forecast_week",
            "as_of_week",
            "policy",
            "interval_lower_ml",
            "interval_upper_ml",
        )
    ):
        raise ValueError(
            "support_context cannot replace forecast time, interval or policy"
        )
    for forecast in forecasts:
        week = _finite_scalar(forecast["week"], "Forecast week")
        lower, upper = forecast.get("lower_fvc_ml"), forecast.get("upper_fvc_ml")
        support = assess_forecast_support(
            forecast_week=week,
            as_of_week=current,
            policy=policy,
            interval_lower_ml=lower,
            interval_upper_ml=upper,
            **context,
        )
        risk = relative_fvc_decline_risk(
            forecast["mean_fvc_ml"],
            forecast["observation_sd_ml"],
            reference_fvc_ml,
            relative_decline,
            interval_lower_ml=lower,
            interval_upper_ml=upper,
            interval_method=forecast.get("interval_method"),
        )
        rows.append(
            {
                "week": week,
                "forecast_lead_weeks": week - current,
                "decline_risk": risk,
                "support": support,
                "risk_reporting_status": "abstain_from_interpretation"
                if support["abstain"]
                else "research_model_based_probability",
            }
        )
    if not rows:
        raise ValueError("At least one forecast is required")
    return {
        "status": "research_only_monitoring_summary",
        "clinical_validation": False,
        "as_of_week": current,
        "reference_fvc_ml": float(reference_fvc_ml),
        "forecasts": rows,
        "scope": "Research support and uncertainty summary only; no PPF or COPD diagnosis, treatment recommendation, or validated clinical scheduling advice.",
    }
