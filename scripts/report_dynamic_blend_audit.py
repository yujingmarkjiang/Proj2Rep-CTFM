#!/usr/bin/env python3
"""Independently verify locked blend weights and matched forecast components."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/forecast_improvement_audit/dynamic_blend_summary.json",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh fixed-model audit output")
    base = ROOT / "results/dynamic_blend_v1"
    checkpoint = ROOT / "checkpoints/dynamic_blend_v1"
    lock = json.loads((base / "selection_locked_before_validation.json").read_text())
    actual = {p.name: sha256(p) for p in checkpoint.iterdir() if p.is_file()}
    if actual != lock["checkpoint_sha256"] or lock["validation_opened"]:
        raise ValueError("Blend checkpoint differs from its pre-validation lock")
    source = base / "evaluations.json"
    evaluations = json.loads(source.read_text())
    monitor_source = ROOT / "results/sequential_monitor_v1/evaluations.json"
    monitor = json.loads(monitor_source.read_text())
    result = {
        "status": "passed_independent_dynamic_blend_audit",
        "comparisons": {},
        "component_replay_max_difference_ml": {},
    }
    for kind in ["clinical", "fusion"]:
        for count in [1, 2]:
            name = f"{kind}_updates_{count}"
            methods = evaluations[name]["patient_predictions"]
            reference = monitor[f"matched_updates_{count}"]["patient_predictions"]
            lookup = {
                "static_prior": f"static_{kind}",
                "latest_fvc": "recent_fvc",
                "GP_updated": f"updated_{kind}",
            }
            blend = {p["patient_id"]: p for p in methods["blend"]}
            if len(blend) != len(methods["blend"]):
                raise ValueError("Duplicate blend patient")
            differences = {}
            for component, prior_method in lookup.items():
                rows = {r["patient_id"]: r for r in methods[component]}
                old = {r["patient_id"]: r for r in reference[prior_method]}
                if set(rows) != set(blend) or set(old) != set(blend):
                    raise ValueError(
                        "Blend and retained components use different people"
                    )
                maximum = 0.0
                for pid, row in rows.items():
                    fixed = old[pid]
                    if (
                        row["forecast_weeks"] != blend[pid]["forecast_weeks"]
                        or row["observed_fvc_ml"] != blend[pid]["observed_fvc_ml"]
                        or row["forecast_weeks"] != fixed["forecast_weeks"]
                        or row["observed_fvc_ml"] != fixed["observed_fvc_ml"]
                    ):
                        raise ValueError(
                            "A comparison changed its future measurement identities"
                        )
                    maximum = max(
                        maximum,
                        float(
                            np.max(
                                np.abs(
                                    np.asarray(row["predicted_fvc_ml"])
                                    - fixed["predicted_fvc_ml"]
                                )
                            )
                        ),
                    )
                if maximum > 1e-6:
                    raise ValueError(
                        "Retained component predictions changed beyond FP64 rounding"
                    )
                differences[component] = maximum
            scored = {k: patient_metrics(rows) for k, rows in methods.items()}
            result["comparisons"][name] = {
                f"blend_minus_{reference}": paired_patient_comparison(
                    scored["blend"], scored[reference]
                )
                for reference in lookup
            }
            result["component_replay_max_difference_ml"][name] = differences
    result.update(
        original_monitor_components_and_matched_future_panels_preserved=True,
        source_sha256={
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                source,
                monitor_source,
                base / "selection_locked_before_validation.json",
            ]
        },
        audit_script_sha256=sha256(__file__),
        helper_sha256=sha256(
            Path(__file__).with_name("audit_forecast_improvements.py")
        ),
        fitting_scores_are_unbiased_OOF=False,
        monitor_nuisance_fitted_on_all65_training_outcomes=True,
        validation_used_for_weight_fitting_or_selection=False,
        fresh_independent_clinical_validation=False,
        scope="Paired descriptive patient-bootstrap comparisons; unadjusted CIs and repeated development validation",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
