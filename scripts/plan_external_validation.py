#!/usr/bin/env python3
'Training-only precision scenarios for a future, locked external study.'

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.dynamic_blend import DynamicBlend


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def training_records(path, expected=65):
    records = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    records = [r for r in records if r.get("task") == "fibrosis"]
    if len(records) != expected or any(r.get("split") != "train" for r in records):
        raise ValueError("Planning accepts the specified training partition only")
    ids = [r["patient_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training patient")
    for row in records:
        targets = row["targets"]
        weeks = [float(x["week"]) for x in targets]
        values = [float(x["fvc_ml"]) for x in targets]
        initial = [row["baseline_week"], row["landmark_week"], row["baseline_fvc_ml"]]
        if (
            not np.isfinite([*initial, *weeks, *values]).all()
            or row["baseline_fvc_ml"] <= 0
            or any(x <= 0 for x in values)
            or len(set(weeks)) != len(weeks)
            or any(x <= max(initial[:2]) for x in weeks)
        ):
            raise ValueError("Invalid training measurement values or clocks")
    return records


def verify_fold_exclusion(patient_ids, fold_ids, receipts):
    """Check every reused slope was fitted without that patient's outcomes."""
    ids = list(patient_ids)
    if len(ids) != len(set(ids)) or len(ids) != len(fold_ids):
        raise ValueError("OOF patient identities are not unique and aligned")
    indexed = {int(x["fold"]): x for x in receipts}
    if len(indexed) != len(receipts):
        raise ValueError("Duplicate OOF fold receipt")
    universe = set(ids)
    for pid, fold in zip(ids, fold_ids, strict=True):
        receipt = indexed[int(fold)]
        fit = set(receipt["fitting_patient_ids"])
        held = set(receipt["held_out_patient_ids"])
        if fit & held or fit | held != universe or pid in fit or pid not in held:
            raise ValueError("Training prior patient exclusion could not be verified")


def landmark_case(row, horizon=26, tolerance=4, maximum_after_initial=52):
    """One nominal-horizon target, nearest within inclusive tolerance; tie earlier."""
    ordered = sorted(row["targets"], key=lambda x: x["week"])
    if len(ordered) < 2:
        return None, "fewer_than_two_post_baseline_pfts"
    assessment = float(ordered[1]["week"])
    nominal = assessment + horizon
    if nominal > float(row["landmark_week"]) + maximum_after_initial:
        return None, "nominal_forecast_beyond_initial_assessment_support"
    future = ordered[2:]
    if not future:
        return None, "no_measurement_after_second_pft"
    candidates = [x for x in future if abs(x["week"] - nominal) <= tolerance]
    if not candidates:
        if future[-1]["week"] < nominal - tolerance:
            reason = "followup_ends_before_window"
        elif future[0]["week"] > nominal + tolerance:
            reason = "first_future_measurement_after_window"
        else:
            reason = "measurements_skip_window"
        return None, reason
    target = min(candidates, key=lambda x: (abs(x["week"] - nominal), x["week"]))
    return {
        "assessment_week": assessment,
        "prediction_week": nominal,
        "history": [{k: x[k] for k in ("week", "fvc_ml")} for x in ordered[:2]],
        "targets": [target],
    }, None


def paired_patient_difference(enhanced_errors, comparator_errors):
    """A patient's visits are averaged before that patient enters the analysis."""
    first, second = (
        np.asarray(enhanced_errors, float),
        np.asarray(comparator_errors, float),
    )
    if first.ndim != 1 or first.shape != second.shape or not len(first):
        raise ValueError("Need matched visit errors within one patient")
    if not np.isfinite(np.r_[first, second]).all():
        raise ValueError("Errors must be finite")
    return float(np.mean(np.abs(first)) - np.mean(np.abs(second)))


def anticipated_half_width(sd_ml, n, sites=None, site_icc=0.0, alpha=0.05):
    if not np.isfinite([sd_ml, site_icc, alpha]).all() or sd_ml <= 0:
        raise ValueError("Need positive finite SD and finite assumptions")
    if not 0 < alpha < 1 or not 0 <= site_icc < 1 or n < 2:
        raise ValueError("Invalid interval assumptions")
    if sites is None:
        if site_icc != 0:
            raise ValueError("Site ICC needs a specified number of sites")
        variance, df = sd_ml**2 / n, n - 1
    else:
        if sites < 3 or n < sites * 2 or n % sites:
            raise ValueError(
                "Site planning uses at least three balanced sites, two patients each"
            )
        variance = sd_ml**2 * ((1 - site_icc) / n + site_icc / sites)
        df = sites - 1
    return float(t.ppf(1 - alpha / 2, df) * math.sqrt(variance))


def minimum_evaluable_n(sd_ml, half_width_ml, sites=None, site_icc=0.0, alpha=0.05):
    """Smallest balanced plug-in N; None means a fixed-site precision floor."""
    if not np.isfinite(half_width_ml) or half_width_ml <= 0:
        raise ValueError("Precision target must be positive and finite")
    
    unit = 1 if sites is None else sites
    low = 2
    anticipated_half_width(sd_ml, low * unit, sites, site_icc, alpha)
    if sites is not None:
        floor = t.ppf(1 - alpha / 2, sites - 1) * sd_ml * math.sqrt(site_icc / sites)
        if half_width_ml <= floor:
            return None
    high = low
    while (
        anticipated_half_width(sd_ml, high * unit, sites, site_icc, alpha)
        > half_width_ml
    ):
        high *= 2
        if high * unit > 100_000_000:
            raise ValueError("Requested precision exceeds the bounded planning search")
    while low < high:
        middle = (low + high) // 2
        if (
            anticipated_half_width(sd_ml, middle * unit, sites, site_icc, alpha)
            <= half_width_ml
        ):
            high = middle
        else:
            low = middle + 1
    return int(low * unit)


def recruitment_target(evaluable_n, missing_fraction, sites=None):
    if evaluable_n is None:
        return None
    if not np.isfinite(missing_fraction) or not 0 <= missing_fraction < 1:
        raise ValueError("Missing-outcome fraction must lie in [0, 1)")
    unit = 1 if sites is None else sites
    return unit * math.ceil(evaluable_n / unit / (1 - missing_fraction))


def simulate_intervals(
    centered_pool, sd_ml, n, trials, seed, sites=None, site_icc=0.0, alpha=0.05
):
    'Null simulations resample whole patient differences, never separate visits.'
    anticipated_half_width(sd_ml, n, sites, site_icc, alpha)
    pool = np.asarray(centered_pool, float)
    if pool.ndim != 1 or len(pool) < 3 or not np.isfinite(pool).all() or trials < 100:
        raise ValueError("Need a finite empirical pool and at least 100 trials")
    pool = pool - pool.mean()
    if pool.std() <= 0:
        raise ValueError("Patient planning differences need nonzero variability")
    pool = pool / pool.std()  
    rng = np.random.default_rng(seed)
    means, half_widths = [], []
    df = n - 1 if sites is None else sites - 1
    critical = float(t.ppf(1 - alpha / 2, df))
    for start in range(0, trials, 128):
        count = min(128, trials - start)
        draw = rng.choice(pool, size=(count, n)) * sd_ml * math.sqrt(1 - site_icc)
        if sites is None:
            mean = draw.mean(axis=1)
            se = draw.std(axis=1, ddof=1) / math.sqrt(n)
        else:
            site_means = draw.reshape(count, sites, n // sites).mean(axis=2)
            site_means += rng.normal(0, sd_ml * math.sqrt(site_icc), (count, sites))
            mean = site_means.mean(axis=1)
            se = site_means.std(axis=1, ddof=1) / math.sqrt(sites)
        means.extend(mean.tolist())
        half_widths.extend((critical * se).tolist())
    return np.asarray(means), np.asarray(half_widths)


def interval_operating_characteristics(means, half_widths, effect_ml):
    estimates = np.asarray(means) + effect_ml
    widths = np.asarray(half_widths)
    lower, upper = estimates - widths, estimates + widths
    coverage = float(np.mean((lower <= effect_ml) & (upper >= effect_ml)))
    benefit = float(np.mean(upper < 0))
    excluded = float(np.mean((upper < 0) | (lower > 0)))
    trials = len(estimates)
    return {
        "assumed_true_delta_ml": float(effect_ml),
        "trials": trials,
        "coverage_95": coverage,
        "coverage_mcse": math.sqrt(coverage * (1 - coverage) / trials),
        "probability_ci_entirely_below_zero": benefit,
        "benefit_probability_mcse": math.sqrt(benefit * (1 - benefit) / trials),
        "probability_ci_excludes_zero_either_direction": excluded,
        "mean_half_width_ml": float(widths.mean()),
        "half_width_p10_ml": float(np.quantile(widths, 0.1)),
        "half_width_p90_ml": float(np.quantile(widths, 0.9)),
    }


def training_variability(config):
    rows = training_records(ROOT / config["training_manifest"])
    ids = {r["patient_id"] for r in rows}
    grid = json.loads((ROOT / config["candidate_grid"]).read_text())
    candidate_index = {r["candidate_id"]: i for i, r in enumerate(grid)}
    if len(candidate_index) != len(grid):
        raise ValueError("Duplicate prior candidate identities")
    with np.load(ROOT / config["prior_oof"], allow_pickle=False) as archive:
        patient_ids = archive["patient_ids"].tolist()
        folds = archive["fold_ids"].tolist()
        slopes = archive["slopes"].copy()
    if set(patient_ids) != ids or slopes.shape != (len(grid), len(rows)):
        raise ValueError("Training-only OOF identity/shape mismatch")
    if not np.isfinite(slopes).all():
        raise ValueError("Non-finite training OOF prior")
    receipts = json.loads((ROOT / config["fold_receipts"]).read_text())
    verify_fold_exclusion(patient_ids, folds, receipts)
    positions = {pid: i for i, pid in enumerate(patient_ids)}
    prior_indices = {}
    for kind, path in config["prior_checkpoints"].items():
        candidate = json.loads((ROOT / path / "model_config.json").read_text())[
            "candidate"
        ]
        i = candidate_index[candidate["candidate_id"]]
        if candidate != grid[i]:
            raise ValueError("Locked prior family differs from the OOF candidate")
        prior_indices[kind] = i
    blend = DynamicBlend.load(ROOT / config["blend_checkpoint"])
    support = config["maximum_forecast_weeks_after_initial_assessment"]
    outputs = {}
    for endpoint in config["training_replay_endpoints"]:
        patients, exclusions = [], []
        for row in rows:
            pid = row["patient_id"]
            if endpoint["kind"] == "all_future_patient_mae":
                case, reason = landmark_case(row, 26, 1_000_000, support)
                if case is not None:
                    case["targets"] = sorted(row["targets"], key=lambda x: x["week"])[
                        2:
                    ]
            else:
                case, reason = landmark_case(
                    row, endpoint["horizon_weeks"], endpoint["tolerance_weeks"], support
                )
            if case is None:
                exclusions.append({"patient_id": pid, "reason": reason})
                continue
            target_weeks = [x["week"] for x in case["targets"]]
            weeks = (
                target_weeks
                if endpoint["kind"] == "all_future_patient_mae"
                else [case["prediction_week"]]
            )
            truth = np.asarray([x["fvc_ml"] for x in case["targets"]])
            errors = {}
            for kind, index in prior_indices.items():
                result = blend.predict(
                    row,
                    slopes[index, positions[pid]],
                    case["history"],
                    weeks,
                    case["assessment_week"],
                )
                errors[kind] = np.asarray(result["mean_fvc_ml"]) - truth
            patients.append(
                {
                    "patient_id": pid,
                    "prior_fold": int(folds[positions[pid]]),
                    "assessment_week": case["assessment_week"],
                    "forecast_weeks": weeks,
                    "outcome_weeks": target_weeks,
                    "visits": len(truth),
                    "observed_target_beyond_initial52": any(
                        x > row["landmark_week"] + support for x in target_weeks
                    ),
                    "paired_delta_ml": paired_patient_difference(
                        errors["enhanced"], errors["text"]
                    ),
                    "joint_ct_text_vs_clinical_delta_ml": paired_patient_difference(
                        errors["enhanced"], errors["clinical"]
                    ),
                }
            )
        values = np.asarray([r["paired_delta_ml"] for r in patients])
        if len(values) < 3:
            raise ValueError("Too few training patients for the planned variance proxy")
        outputs[endpoint["name"]] = {
            "endpoint": endpoint,
            "training_patients": len(rows),
            "nominal_support_excluded_patients": sum(
                r["reason"] == "nominal_forecast_beyond_initial_assessment_support"
                for r in exclusions
            ),
            "eligible_patients": len(patients),
            "target_visits": sum(r["visits"] for r in patients),
            "ineligible_patients": len(exclusions),
            "exclusion_reasons": {
                reason: sum(r["reason"] == reason for r in exclusions)
                for reason in sorted({r["reason"] for r in exclusions})
            },
            "patient_delta_sd_ml": float(values.std(ddof=1)),
            "joint_ct_text_vs_clinical_delta_sd_ml": float(
                np.std(
                    [r["joint_ct_text_vs_clinical_delta_ml"] for r in patients], ddof=1
                )
            ),
            "observed_target_beyond_initial52_patients": sum(
                r["observed_target_beyond_initial52"] for r in patients
            ),
            "centered_patient_delta_ml": (values - values.mean()).tolist(),
            "patients": patients,
            "exclusions": exclusions,
            "mean_effect_discarded_for_planning": True,
            "unbiased_performance_estimate": False,
        }
    return outputs


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/external_validation_planning.json",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output_dir or ROOT / config["output_dir"]
    if output.exists():
        raise FileExistsError("Choose a fresh planning output directory")
    if config["clinician_approved_equivalence_margin_ml"] is not None:
        raise ValueError(
            "Equivalence analysis needs a separate clinically approved protocol revision"
        )
    pinned = config["source_sha256"]
    before = {name: sha(ROOT / name) for name in pinned}
    if before != pinned:
        raise ValueError("A pinned training/model planning input changed")
    output.mkdir(parents=True)
    lock = {
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "config_sha256": sha(args.config),
        "script_sha256": sha(__file__),
        "source_sha256": before,
        "external_outcomes_read": False,
        "reused_validation_outcomes_read": False,
        "training_outcomes_only": True,
        "purpose": "draft precision and operating-characteristic planning; not a trial registration or clinical margin approval",
    }
    write_json(output / "planning_lock.json", lock)
    with threadpool_limits(limits=4):
        replay = training_variability(config)
    write_json(output / "training_variability.json", replay)
    primary = replay[config["primary_training_variance_endpoint"]]
    sd = primary["patient_delta_sd_ml"]
    precision_rows, simulation_rows = [], []
    for scenario_index, scenario in enumerate(config["site_scenarios"]):
        sites, icc = scenario["sites"], scenario["paired_difference_icc"]
        for multiplier in config["sd_multipliers"]:
            for target in config["ci_half_width_targets_ml"]:
                n = minimum_evaluable_n(sd * multiplier, target, sites, icc)
                precision_rows.append(
                    {
                        "scenario": scenario["name"],
                        "sites": sites,
                        "assumed_paired_difference_icc": icc,
                        "sd_multiplier": multiplier,
                        "assumed_patient_delta_sd_ml": sd * multiplier,
                        "target_95ci_half_width_ml": target,
                        "minimum_plug_in_evaluable_patients": n,
                        "unattainable_with_fixed_sites": n is None,
                        **{
                            f"recruit_with_{round(100 * fraction)}pct_missing": recruitment_target(
                                n, fraction, sites
                            )
                            for fraction in config["missing_outcome_fractions"]
                        },
                    }
                )
        for requested_n in config["evaluable_patient_grid"]:
            n = (
                requested_n
                if sites is None
                else sites * math.ceil(max(2 * sites, requested_n) / sites)
            )
            means, widths = simulate_intervals(
                primary["centered_patient_delta_ml"],
                sd,
                n,
                config["simulation_trials"],
                config["seed"] + scenario_index * 100_000 + n,
                sites,
                icc,
            )
            for multiplier in config["sd_multipliers"]:
                for effect in config["assumed_effects_ml"]:
                    simulation_rows.append(
                        {
                            "scenario": scenario["name"],
                            "sites": sites,
                            "assumed_paired_difference_icc": icc,
                            "requested_patient_grid_n": requested_n,
                            "evaluable_patients": n,
                            "sd_multiplier": multiplier,
                            "assumed_patient_delta_sd_ml": sd * multiplier,
                            **interval_operating_characteristics(
                                means * multiplier, widths * multiplier, effect
                            ),
                        }
                    )
    write_csv(output / "precision_targets.csv", precision_rows)
    write_csv(output / "operating_characteristics.csv", simulation_rows)
    after = {name: sha(ROOT / name) for name in pinned}
    if after != before:
        raise AssertionError("Planning modified a pinned source artifact")
    summary = {
        "status": "completed_draft_training_only_external_precision_planning",
        "primary_endpoint_status": "draft_26_week_after_second_post_baseline_PFT_plus_minus4_weeks_pending_clinical_and_external_metadata_review",
        "primary_contrast": "locked_CT_plus_Qwen_text_prior_blend_minus_locked_Qwen_text_prior_blend",
        "primary_training_variability_patients": primary["eligible_patients"],
        "primary_training_patient_delta_sd_ml": sd,
        "training_variance_is_optimism_free": False,
        "observed_development_effect_used_for_power": False,
        "external_or_validation_outcomes_read": False,
        "one_patient_is_analysis_unit": True,
        "site_iccs_and_effects_and_attrition_are_assumptions": True,
        "equivalence_margin_ml": None,
        "meaningful_negative_or_equivalence_claim_supported": False,
        "precision_rows": len(precision_rows),
        "simulation_rows": len(simulation_rows),
        "simulation_trials_per_N_site_scenario": config["simulation_trials"],
        "source_sha256_unchanged": after == before,
        "scope_limits": [
            "Both prior families were selected using TRAIN65; GP and blend nuisance used all TRAIN65 outcomes. Patient-excluded OOF slopes do not make this replay an unbiased performance estimate.",
            "Variance may differ externally; SD multipliers and site ICC assumptions are sensitivities, not confidence bounds.",
            "Precision targets and illustrative effects are not clinician-approved clinically important differences.",
            "Planning addresses the paired primary error difference only, not adequate precision for calibration, subgroups, clinical utility, safety, or mortality.",
            "Balanced-site and non-informative missingness assumptions require revision using external metadata before outcome access.",
            "Primary fixed-horizon prediction is compared with one outcome nearest the nominal horizon within the frozen tolerance, never interpolated.",
        ],
    }
    write_json(output / "summary.json", summary)
    print(
        json.dumps(
            {
                "output": str(output),
                "primary_train_n": primary["eligible_patients"],
                "planning_sd_ml": sd,
                "external_outcomes_read": False,
            }
        )
    )


if __name__ == "__main__":
    main()
