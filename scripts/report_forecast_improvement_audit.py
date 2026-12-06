#!/usr/bin/env python3
"""Independent paired-patient audit of the fixed forecasting/updating studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from audit_forecast_improvements import (
    paired_patient_comparison,
    patient_metrics,
    sha256,
)

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def interval_reliability(rows, seed, draws=5000):
    """Bootstrap patient panels rather than individual correlated follow-up visits."""
    if not rows:
        raise ValueError("Need patient panels for interval replay")
    coverage = np.asarray([r["model_based_visit_coverage"] for r in rows], float)
    complete = np.asarray([r["model_based_trajectory_covered"] for r in rows], float)
    widths = np.asarray([r["mean_band_width_ml"] for r in rows], float)
    if (
        not np.isfinite(np.r_[coverage, complete, widths]).all()
        or ((coverage < 0) | (coverage > 1)).any()
        or (widths < 0).any()
    ):
        raise ValueError("Invalid interval replay metrics")
    index = np.random.default_rng(seed).integers(0, len(rows), (draws, len(rows)))
    return {
        "patients": len(rows),
        "patient_mean_pointwise_coverage": float(coverage.mean()),
        "patient_bootstrap_pointwise_coverage_CI95": np.quantile(
            coverage[index].mean(1), [0.025, 0.975]
        ).tolist(),
        "complete_trajectory_coverage": float(complete.mean()),
        "patient_bootstrap_complete_trajectory_CI95": np.quantile(
            complete[index].mean(1), [0.025, 0.975]
        ).tolist(),
        "mean_patient_band_width_ml": float(widths.mean()),
        "nominal_band": "90% pointwise Gaussian observation bands; not90% simultaneous trajectory bands",
        "clinical_coverage_established": False,
    }


def verify_matched_panels(evaluations):
    expected = None
    for count in range(3):
        evaluation = evaluations[f"matched_updates_{count}"]
        for method, rows in evaluation["patient_predictions"].items():
            current = {}
            for row in rows:
                pid = row["patient_id"]
                if pid in current:
                    raise ValueError("Repeated patient panel in a matched state")
                weeks, truth = row["forecast_weeks"], row["observed_fvc_ml"]
                if len(weeks) != row["visits"] or len(truth) != len(weeks):
                    raise ValueError("Incorrect reported future panel length")
                if any(week <= row["assessment_week"] for week in weeks):
                    raise ValueError("A forecast did not follow its assessment")
                current[pid] = (tuple(weeks), tuple(truth))
            if expected is None:
                expected = current
            elif current != expected:
                raise ValueError(
                    f"Future patient/visit identity changed: state{count}/{method}"
                )
    return {
        "patients": len(expected),
        "future_visits": sum(len(v[0]) for v in expected.values()),
        "all_three_states_and_six_methods_match_exactly": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/forecast_improvement_audit/final_summary.json",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh audit output")
    folders = {
        "two_scale": ROOT / "results/forecast_two_scale_v1",
        "stack": ROOT / "results/stacked_forecast_v2",
        "monitor": ROOT / "results/sequential_monitor_v1",
    }
    for folder in folders.values():
        if not (folder / "selection_locked_before_validation.json").exists():
            raise ValueError("Each study must lock selection before an outcome audit")
    monitor_path = folders["monitor"] / "evaluations.json"
    monitor = read(monitor_path)
    checked = verify_matched_panels(monitor)
    results = {
        "matched_monitoring_panels": checked,
        "static_models": {},
        "monitoring": {},
        "pointwise_band_reliability": {},
    }
    fixed_reference = (
        ROOT
        / "results/regularized_fusion_v2/evaluations/clinical_reference_alpha1.json"
    )
    reference = patient_metrics(read(fixed_reference), "validation")
    sources = [monitor_path, fixed_reference]
    for name, path in [
        (
            "two_scale_training_CV_selected",
            folders["two_scale"] / "evaluations/selected_cv.json",
        ),
        ("stack_training_CV_selected", folders["stack"] / "evaluations/selected.json"),
    ]:
        sources.append(path)
        results["static_models"][name] = paired_patient_comparison(
            patient_metrics(read(path), "validation"), reference
        )
    for count in range(3):
        panel = monitor[f"matched_updates_{count}"]["patient_predictions"]
        scored = {name: patient_metrics(rows) for name, rows in panel.items()}
        results["monitoring"][f"updates_{count}"] = {
            "updated_fusion_vs_recent_FVC": paired_patient_comparison(
                scored["updated_fusion"], scored["recent_fvc"]
            ),
            "updated_clinical_vs_recent_FVC": paired_patient_comparison(
                scored["updated_clinical"], scored["recent_fvc"]
            ),
            "updated_fusion_vs_static_fusion": paired_patient_comparison(
                scored["updated_fusion"], scored["static_fusion"]
            ),
            "updated_fusion_vs_recent_two_slope": paired_patient_comparison(
                scored["updated_fusion"], scored["recent_two_slope"]
            ),
            "updated_fusion_vs_updated_clinical": paired_patient_comparison(
                scored["updated_fusion"], scored["updated_clinical"]
            ),
        }
        results["pointwise_band_reliability"][f"updates_{count}"] = {
            name: interval_reliability(panel[name], 20261124 + count)
            for name in ["updated_clinical", "updated_fusion"]
        }
    results["matched_zero_vs_two_updates"] = paired_patient_comparison(
        patient_metrics(
            monitor["matched_updates_2"]["patient_predictions"]["updated_fusion"]
        ),
        patient_metrics(
            monitor["matched_updates_0"]["patient_predictions"]["updated_fusion"]
        ),
    )
    baseline = patient_metrics(
        monitor["baseline_all_future"]["patient_predictions"]["static_clinical"]
    )
    replay = paired_patient_comparison(baseline, reference)
    if abs(replay["delta_mae_candidate_minus_reference_ml"]) > 1e-6:
        raise ValueError(
            "Monitor baseline control disagrees with the retained fixed clinical reference"
        )
    results["all_future_clinical_control_replay"] = replay
    results.update(
        status="passed_independent_patient_clustered_audit",
        model_selection_changed_by_audit=False,
        old_test_or_calibration_outcomes_opened=False,
        fresh_independent_clinical_validation=False,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in sources},
        helper_sha256=sha256(
            Path(__file__).with_name("audit_forecast_improvements.py")
        ),
        report_script_sha256=sha256(__file__),
        multiplicity="Descriptive unadjusted CIs for fixed prespecified comparisons; do not select models from these intervals",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": results["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
