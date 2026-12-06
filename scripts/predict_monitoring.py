#!/usr/bin/env python3
'Summarize research FVC crossing risk and prospective PFT information gain.'

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from predict_lung_trajectory import baseline_inputs, known_updates, predict_trajectory
from predict_osic_fvc import BASELINE_KEYS, sha256
from train_osic_forecast import ROOT

from lungct.monitoring import (
    MonitoringPolicy,
    build_monitoring_report,
    candidate_measurement_information,
    candidate_measurement_information_from_joint_covariance,
)


def _measurement_candidates(current, target, delays, policy):
    if not np.isfinite(target) or target <= current:
        raise ValueError("Information target must be finite and after the as-of week")
    delays = np.asarray(delays, float)
    if (
        delays.ndim != 1
        or not len(delays)
        or not np.isfinite(delays).all()
        or (delays <= 0).any()
        or len(np.unique(delays)) != len(delays)
    ):
        raise ValueError("Candidate delays must be unique, finite positive weeks")
    included, excluded = [], []
    for delay in delays:
        reason = None
        if current + delay > target:
            reason = "candidate_after_fixed_target"
        elif not policy.min_lead_weeks <= delay <= policy.max_lead_weeks:
            reason = "candidate_outside_declared_horizon"
        if reason is None:
            included.append(float(current + delay))
        else:
            excluded.append({"delay_weeks": float(delay), "reason": reason})
    supported = policy.min_lead_weeks <= target - current <= policy.max_lead_weeks
    unavailable = None
    if not included or not supported:
        unavailable = {
            "status": "candidate_measurement_analysis_unavailable",
            "reason": "fixed_target_outside_declared_horizon"
            if not supported
            else "no_eligible_candidate_measurement_times",
            "as_of_week": current,
            "fixed_target_week": target,
            "candidates": [],
            "future_measurement_values_used": False,
        }
    return included, excluded, unavailable


def predict_monitoring(
    record,
    weeks,
    run_dir,
    *,
    as_of_week=None,
    interval_level=0.90,
    policy=None,
    relative_decline=0.10,
    information_target_week=None,
    candidate_delay_weeks=(4, 8, 12, 26, 52),
):
    'Add transparent monitoring summaries to the saved state-model forecast.'
    policy = MonitoringPolicy() if policy is None else policy
    trajectory = predict_trajectory(
        record,
        weeks,
        run_dir,
        as_of_week=as_of_week,
        interval_level=interval_level,
    )
    baseline = trajectory["baseline"]
    current = trajectory["as_of_week"]
    forecasts = [
        {
            "week": row["week"],
            "mean_fvc_ml": row["mean_fvc_ml"],
            "observation_sd_ml": row["observation_sd_ml"],
            "lower_fvc_ml": row["model_based_lower_fvc_ml"],
            "upper_fvc_ml": row["model_based_upper_fvc_ml"],
            "interval_method": trajectory["intervals"]["type"],
        }
        for row in trajectory["predictions"]
    ]
    summary = build_monitoring_report(
        baseline["baseline_fvc_ml"],
        current,
        forecasts,
        policy=policy,
        relative_decline=relative_decline,
        support_context={
            "input_values": baseline,
            "required_fields": BASELINE_KEYS,
            "uses_ct": trajectory["candidate"] != "clinical",
            
            
            "ct_week": record.get("ct_week", 0.0),
            "ct_quality": record.get("ct_quality"),
            "pft_quality": record.get("pft_quality"),
        },
    )
    target = (
        max(row["week"] for row in forecasts)
        if information_target_week is None
        else float(information_target_week)
    )
    included, excluded, information = _measurement_candidates(
        current, target, candidate_delay_weeks, policy
    )
    if information is None:
        information = candidate_measurement_information(
            trajectory["posterior"]["covariance"],
            trajectory["posterior"]["state_week"],
            trajectory["intervals"]["measurement_sd_ml"],
            included,
            target,
            trajectory["intervals"]["process_noise"],
        )
    information["excluded_candidate_delays"] = excluded
    summary["trajectory"] = trajectory
    summary["measurement_information"] = information
    summary["provenance"] = {
        "trajectory_artifacts": trajectory["provenance"],
        "no_inference_time_fitting": True,
        "future_covariates_or_targets_used": False,
        "policy_scope": "Explicit research gates, not validated clinical thresholds; declare and lock them before evaluating abstention performance.",
    }
    return summary


def predict_advanced_monitoring(
    record,
    weeks,
    model_path,
    *,
    as_of_week=None,
    interval_level=0.90,
    policy=None,
    relative_decline=0.10,
    information_target_week=None,
    candidate_delay_weeks=(4, 8, 12, 26, 52),
):
    'Use the portable random-slope, diffusion or Matérn GP model API.'
    from lungct.advanced_longitudinal import LongitudinalForecaster

    policy = MonitoringPolicy() if policy is None else policy
    baseline, _ = baseline_inputs(record)
    current = float(
        record.get("forecast_as_of_week", baseline["landmark_week"])
        if as_of_week is None
        else as_of_week
    )
    if not np.isfinite(current) or current < baseline["landmark_week"]:
        raise ValueError(
            "As-of week must be finite and not before the assessment landmark"
        )
    weeks = np.asarray(weeks, float)
    if (
        weeks.ndim != 1
        or not len(weeks)
        or not np.isfinite(weeks).all()
        or (weeks < current).any()
    ):
        raise ValueError("Forecast weeks must be finite and at/after the as-of week")
    if not np.isfinite(interval_level) or not 0 < interval_level < 1:
        raise ValueError("Interval level must be strictly between zero and one")
    observations, ignored = known_updates(
        record.get("updates", []), baseline["baseline_week"], current
    )
    model_path = Path(model_path).resolve()
    model = LongitudinalForecaster.load(model_path)
    result = model.predict(baseline, observations, weeks)
    z = NormalDist().inv_cdf(0.5 + interval_level / 2)
    forecasts = [
        {
            "week": float(week),
            "mean_fvc_ml": float(mean),
            "observation_sd_ml": float(sd),
            "lower_fvc_ml": float(mean - z * sd),
            "upper_fvc_ml": float(mean + z * sd),
            "interval_method": "conditional_Gaussian_model_based_observation_interval",
        }
        for week, mean, sd in zip(
            result["weeks"], result["mean_ml"], result["predictive_sd_ml"], strict=True
        )
    ]
    summary = build_monitoring_report(
        baseline["baseline_fvc_ml"],
        current,
        forecasts,
        policy=policy,
        relative_decline=relative_decline,
        support_context={
            "input_values": baseline,
            "required_fields": BASELINE_KEYS,
            "uses_ct": False,
            "pft_quality": record.get("pft_quality"),
        },
    )
    target = float(
        max(weeks) if information_target_week is None else information_target_week
    )
    included, excluded, information = _measurement_candidates(
        current, target, candidate_delay_weeks, policy
    )
    if information is None:
        joint = model.predict(baseline, observations, [*included, target])
        information = candidate_measurement_information_from_joint_covariance(
            included,
            target,
            joint["latent_covariance_ml2"],
            joint["measurement_variance_ml2"],
            current,
        )
        information["covariance_model"] = model.artifact.get(
            "family", "conditional_Gaussian_longitudinal_model"
        )
    information["excluded_candidate_delays"] = excluded
    summary["measurement_information"] = information
    summary["advanced_forecast"] = {
        "family": model.artifact.get("family"),
        "baseline": baseline,
        "known_pft_updates_used": len(observations),
        "future_pft_updates_ignored": ignored,
        "predictions": forecasts,
        "joint_latent_covariance_ml2": result["latent_covariance_ml2"].tolist(),
        "measurement_variance_ml2": result["measurement_variance_ml2"],
        "interval_level": interval_level,
        "intervals_clinically_calibrated": False,
    }
    summary["provenance"] = {
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "model_training_scope": model.artifact.get("scope"),
        "no_inference_time_fitting": True,
        "future_covariates_or_targets_used": False,
        "policy_scope": "Explicit research gates, not validated clinical thresholds; declare and lock them before evaluating abstention performance.",
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", type=Path, required=True)
    parser.add_argument("--weeks", nargs="+", type=float, required=True)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "results/encoder_benchmark/clinical_trajectory",
    )
    parser.add_argument("--as-of-week", type=float)
    parser.add_argument("--advanced-model-json", type=Path)
    parser.add_argument("--interval-level", type=float, default=0.90)
    parser.add_argument("--relative-decline", type=float, default=0.10)
    parser.add_argument("--policy-json", type=Path)
    parser.add_argument("--information-target-week", type=float)
    parser.add_argument(
        "--candidate-delay-weeks", nargs="+", type=float, default=[4, 8, 12, 26, 52]
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output exists; use a new output path")
    try:
        record = json.loads(args.record_json.read_text())
        policy = (
            MonitoringPolicy(**json.loads(args.policy_json.read_text()))
            if args.policy_json
            else MonitoringPolicy()
        )
        predict = (
            predict_monitoring
            if args.advanced_model_json is None
            else predict_advanced_monitoring
        )
        result = predict(
            record,
            args.weeks,
            args.run_dir
            if args.advanced_model_json is None
            else args.advanced_model_json,
            as_of_week=args.as_of_week,
            interval_level=args.interval_level,
            policy=policy,
            relative_decline=args.relative_decline,
            information_target_week=args.information_target_week,
            candidate_delay_weeks=args.candidate_delay_weeks,
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    result["provenance"]["record_json_sha256"] = sha256(args.record_json)
    if args.policy_json:
        result["provenance"]["policy_json_sha256"] = sha256(args.policy_json)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
