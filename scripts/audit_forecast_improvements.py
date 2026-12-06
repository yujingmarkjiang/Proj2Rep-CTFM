#!/usr/bin/env python3
"""Patient-clustered forecast comparisons and training-only temporal diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def patient_metrics(payload, split=None):
    """Accept already patient-aggregated losses; never pool visit rows as people."""
    if split is not None:
        payload = payload[split]
    if isinstance(payload, dict):
        rows = payload.get("patient_predictions", payload.get("patients"))
    else:
        rows = payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("Need a nonempty list of already aggregated patient losses")
    result = {}
    for row in rows:
        pid = str(row["patient_id"])
        if pid in result:
            raise ValueError(
                "Duplicate patient; aggregate repeated cases before comparison"
            )
        mae = float(row["mae_ml"])
        mse = float(row["mse_ml2"])
        visits = row.get("visits")
        if (
            not np.isfinite([mae, mse]).all()
            or mae < 0
            or mse < 0
            or (visits is not None and (not isinstance(visits, int) or visits < 1))
            or mae**2 > mse + 1e-6 * max(mse, 1.0)
        ):
            raise ValueError("Invalid patient MAE, MSE or visit count")
        result[pid] = {"mae_ml": mae, "mse_ml2": mse, "visits": visits}
    return result


def paired_patient_comparison(candidate, reference, draws=5000, seed=20261120):
    """Paired bootstrap resamples whole patients with equal patient weight."""
    if set(candidate) != set(reference) or len(candidate) < 2:
        raise ValueError("Compared models require the same two or more unique patients")
    if not isinstance(draws, int) or draws < 100:
        raise ValueError("At least100 bootstrap draws are required")
    ids = sorted(candidate)
    for pid in ids:
        a, b = candidate[pid], reference[pid]
        if (
            a["visits"] is not None
            and b["visits"] is not None
            and a["visits"] != b["visits"]
        ):
            raise ValueError(
                "Compared patients have different reported future-visit counts"
            )
    cmae = np.asarray([candidate[p]["mae_ml"] for p in ids])
    rmae = np.asarray([reference[p]["mae_ml"] for p in ids])
    cmse = np.asarray([candidate[p]["mse_ml2"] for p in ids])
    rmse = np.asarray([reference[p]["mse_ml2"] for p in ids])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ids), size=(draws, len(ids)))
    delta_mae = (cmae - rmae)[indices].mean(1)
    delta_rmse = np.sqrt(cmse[indices].mean(1)) - np.sqrt(rmse[indices].mean(1))
    return {
        "patients": len(ids),
        "candidate_mae_ml": float(cmae.mean()),
        "reference_mae_ml": float(rmae.mean()),
        "candidate_rmse_ml": float(np.sqrt(cmse.mean())),
        "reference_rmse_ml": float(np.sqrt(rmse.mean())),
        "delta_mae_candidate_minus_reference_ml": float((cmae - rmae).mean()),
        "delta_mae_patient_bootstrap_CI95_ml": np.quantile(
            delta_mae, [0.025, 0.975]
        ).tolist(),
        "delta_rmse_candidate_minus_reference_ml": float(
            np.sqrt(cmse.mean()) - np.sqrt(rmse.mean())
        ),
        "delta_rmse_patient_bootstrap_CI95_ml": np.quantile(
            delta_rmse, [0.025, 0.975]
        ).tolist(),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "resampling_unit": "Whole patient, preserving paired model losses",
        "negative_delta_favors_candidate": True,
        "scope": "Conditional descriptive comparison of fixed models on reused development patients; no independent clinical validation or multiplicity correction",
    }


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    x, w = np.asarray(values)[order], np.asarray(weights)[order]
    return float(x[np.searchsorted(np.cumsum(w), 0.5 * w.sum(), side="left")])


def training_temporal_diagnostics(records, tau_weeks=(4.0, 13.0, 26.0)):
    """Outcome-fitted oracle ceilings are diagnostics, never deployable models."""
    from scipy.optimize import linprog

    by_patient = []
    short_changes = []
    ratio_drifts = []
    for record in records:
        if record.get("task") != "fibrosis" or record.get("split") != "train":
            raise ValueError(
                "Temporal diagnostics permit fitting fibrosis patients only"
            )
        baseline = float(record["baseline_fvc_ml"])
        baseline_week = float(record["baseline_week"])
        assessment = float(record["landmark_week"])
        targets = sorted(record["targets"], key=lambda v: float(v["week"]))
        weeks = np.asarray([r["week"] for r in targets], float)
        fvc = np.asarray([r["fvc_ml"] for r in targets], float)
        t = (weeks - baseline_week) / 52
        if (
            not len(targets)
            or not np.isfinite(
                np.r_[baseline, baseline_week, assessment, weeks, fvc]
            ).all()
            or baseline <= 0
            or (fvc <= 0).any()
            or (t <= 0).any()
            or (weeks <= assessment).any()
            or len(set(weeks)) != len(weeks)
        ):
            raise ValueError("Invalid fitting baseline or future measurement clock")
        for target, elapsed in zip(targets, t, strict=True):
            if not np.isclose(target["elapsed_years"], elapsed, rtol=1e-10, atol=1e-10):
                raise ValueError("Future elapsed time disagrees with actual baseline")
        change = (fvc - baseline) / 1000
        linear_l2 = float(t @ change / (t @ t))
        linear_l1 = weighted_median(change / t, t)
        e_l2 = 1000 * (t * linear_l2 - change)
        e_l1 = 1000 * (t * linear_l1 - change)
        row = {
            "patient_id": record["patient_id"],
            "visits": len(t),
            "linear_MSE_oracle_mse_ml2": float(np.mean(e_l2**2)),
            "linear_MAE_oracle_mae_ml": float(np.mean(np.abs(e_l1))),
            "two_scale_oracles": {},
        }
        for tau in tau_weeks:
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError("Finite positive transient times required")
            design = np.column_stack([t, -np.expm1(-t / (tau / 52))])
            coef = np.linalg.lstsq(design, change, rcond=None)[0]
            e = 1000 * (design @ coef - change)
            n = len(t)
            lp = linprog(
                np.r_[0.0, 0.0, np.ones(n) / n],
                A_ub=np.vstack(
                    [
                        np.column_stack([design, -np.eye(n)]),
                        np.column_stack([-design, -np.eye(n)]),
                    ]
                ),
                b_ub=np.r_[change, -change],
                bounds=[(None, None), (None, None)] + [(0, None)] * n,
                method="highs",
            )
            if not lp.success or not np.isfinite(lp.x).all():
                raise ValueError("Target-fitted temporal MAE oracle failed")
            row["two_scale_oracles"][str(float(tau))] = {
                "design_rank": int(np.linalg.matrix_rank(design)),
                "MSE_oracle_mse_ml2": float(np.mean(e**2)),
                "MAE_oracle_mae_ml": float(1000 * lp.fun),
                "target_fitted_slope_liters_per_year": float(coef[0]),
                "target_fitted_transient_liters": float(coef[1]),
            }
        gap = np.diff(weeks)
        short_changes.extend(np.abs(np.diff(fvc))[(gap > 0) & (gap <= 2)].tolist())
        if record.get("baseline_percent"):
            expected_ratio = float(record["baseline_percent"]) / baseline
            for target in targets:
                percent = target.get("percent_descriptive_only")
                if percent is not None:
                    ratio_drifts.append(
                        abs(float(percent) / target["fvc_ml"] / expected_ratio - 1)
                    )
        by_patient.append(row)
    if not by_patient:
        raise ValueError("Need fitting patients for temporal diagnostics")
    summary = {
        "patients": len(records),
        "future_measurements": sum(r["visits"] for r in by_patient),
        "linear_MSE_oracle_patient_RMSE_ml": float(
            np.sqrt(np.mean([r["linear_MSE_oracle_mse_ml2"] for r in by_patient]))
        ),
        "linear_MAE_oracle_patient_MAE_ml": float(
            np.mean([r["linear_MAE_oracle_mae_ml"] for r in by_patient])
        ),
        "two_scale_oracles": {},
    }
    for tau in tau_weeks:
        values = [r["two_scale_oracles"][str(float(tau))] for r in by_patient]
        summary["two_scale_oracles"][str(float(tau))] = {
            "target_fitted_patient_RMSE_ml": float(
                np.sqrt(np.mean([v["MSE_oracle_mse_ml2"] for v in values]))
            ),
            "target_fitted_patient_MAE_ml": float(
                np.mean([v["MAE_oracle_mae_ml"] for v in values])
            ),
            "rank_deficient_patients": sum(v["design_rank"] < 2 for v in values),
        }
    summary["short_interval_observed_variation"] = {
        "future_measurement_pairs_at_most_two_weeks_apart": len(short_changes),
        "median_absolute_change_ml": float(np.median(short_changes))
        if short_changes
        else None,
        "p90_absolute_change_ml": float(np.quantile(short_changes, 0.9))
        if short_changes
        else None,
        "interpretation": "Observed variation, not an identified measurement-noise variance or disease effect",
    }
    summary["max_relative_FVC_percent_conversion_drift"] = max(
        ratio_drifts, default=None
    )
    return {
        "scope": "Fitting data only; per-patient coefficients fitted to future outcomes are unattainable oracle diagnostics, not forecasts or validation scores",
        "summary": summary,
        "per_patient": by_patient,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--training-oracle", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh comparison output")
    if args.training_oracle:
        if args.candidate is not None or args.reference is not None:
            raise ValueError("Oracle diagnostics do not accept validation predictions")
        source = ROOT / "data/processed/shared_lung_v1/train.jsonl"
        records = [
            json.loads(line) for line in source.read_text().splitlines() if line.strip()
        ]
        records = [r for r in records if r["task"] == "fibrosis"]
        if len(records) != 65:
            raise ValueError("Unexpected original fitting cohort")
        result = training_temporal_diagnostics(records)
        result["source"] = {
            "path": str(source.relative_to(ROOT)),
            "sha256": sha256(source),
        }
    else:
        if args.candidate is None or args.reference is None:
            raise ValueError(
                "Need both fixed candidate and fixed reference predictions"
            )
        candidate = patient_metrics(json.loads(args.candidate.read_text()), args.split)
        reference = patient_metrics(json.loads(args.reference.read_text()), args.split)
        result = paired_patient_comparison(candidate, reference, args.draws)
        result["source_sha256"] = {
            str(p): sha256(p) for p in [args.candidate, args.reference]
        }
    result["audit_script_sha256"] = sha256(__file__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "status": "completed"}))


if __name__ == "__main__":
    main()
