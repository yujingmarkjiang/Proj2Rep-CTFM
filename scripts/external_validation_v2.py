#!/usr/bin/env python3
"""Account for every eligible patient, then evaluate frozen CT increment."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from external_validation import exposed_ids

from lungct.external_validation import (
    baseline_record,
    file_sha,
    make_artifact_lock,
    paired_metrics,
    read_snapshots,
    verify_artifact_lock,
    write_new_json,
)
from lungct.external_workflow_v2 import (
    full_outcome_flow,
    observed_arrays,
    paired_panel,
    prediction_contrast_diagnostic,
    prediction_flow,
    read_source_flow,
    validate_snapshot_flow,
)


def snapshot_rows(path, config):
    return (
        read_snapshots(path, config, exposed_ids(ROOT))
        if path.read_text().strip()
        else []
    )


def verify_flow_independence(flow):
    known = exposed_ids(ROOT)
    if any(row["landmark_eligible"] and row["patient_id"] in known for row in flow):
        raise ValueError(
            "Eligible source flow contains a previously exposed identifier"
        )


def freeze(args):
    old = json.loads(args.parent_lock.read_text())
    verify_artifact_lock(ROOT, old)
    paths = [ROOT / row["path"] for row in old["files"]]
    paths.append(args.parent_lock)
    paths += list((ROOT / "src/lungct").glob("*.py"))
    paths += list((ROOT / "scripts").glob("*.py"))
    paths += [
        ROOT / "docs" / name
        for name in [
            "EXTERNAL_VALIDATION_V2.md",
            "FVC_CALIBRATION.md",
            "FVC_MISSINGNESS_SENSITIVITY.md",
            "MONITOR_REFINEMENT_V2.md",
        ]
    ]
    paths += list((ROOT / "data/templates/external_fvc_v2").glob("*.json*"))
    paths += [
        ROOT / "tests" / name
        for name in [
            "test_external_workflow_v2.py",
            "test_fvc_calibration_v2.py",
            "test_fvc_missingness_v2.py",
            "test_monitor_refinement_v2.py",
        ]
    ]
    config = json.loads(args.protocol.read_text())
    for directory in [
        *config["arms"].values(),
        config["monitor_checkpoint"],
        config["blend_checkpoint"],
    ]:
        checkpoint = ROOT / directory
        if not (checkpoint / "model_config.json").is_file():
            raise ValueError("A configured checkpoint is missing its model identity")
        paths += [path for path in checkpoint.rglob("*") if path.is_file()]
    lock = make_artifact_lock(ROOT, paths, args.protocol)
    lock.update(
        created_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        protocol_status=config["status"],
        parent_lock_path=str(args.parent_lock.resolve()),
        parent_lock_sha256=file_sha(args.parent_lock),
        external_outcomes_read=False,
    )
    write_new_json(args.output, lock)
    print(
        json.dumps(
            {
                "files_locked": len(lock["files"]),
                "parent_v1_unchanged": True,
                "external_outcomes_read": False,
            }
        )
    )


def audit(args):
    config = json.loads(args.protocol.read_text())
    flow = read_source_flow(args.source_flow)
    verify_flow_independence(flow)
    rows = snapshot_rows(args.snapshots, config)
    eligible = validate_snapshot_flow(flow, rows)
    result = {
        "source_people": len(flow),
        "landmark_eligible_people": len(eligible),
        "available_snapshots": len(rows),
        "eligible_without_snapshots": len(eligible) - len(rows),
        "snapshot_sha256": file_sha(args.snapshots),
        "source_flow_sha256": file_sha(args.source_flow),
        "protocol_sha256": file_sha(args.protocol),
        "future_outcome_values_read": 0,
        "scope": "Custodian-attested clinical eligibility, verified structural/temporal snapshot rules; no future outcomes opened",
    }
    write_new_json(args.output, result)
    print(json.dumps(result))


def load_banks(manifest_path, row, metadata, required):
    """Input absence is counted; identity/checksum mismatches remain fatal."""
    if not manifest_path.exists():
        return (
            {},
            {bank: "feature_manifest_missing" for bank in required},
            {"manifest_path": str(manifest_path), "available": False, "files": {}},
        )
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("patient_id") != row["patient_id"]
        or manifest.get("source_volume_sha256") != row["ct"]["source_volume_sha256"]
    ):
        raise ValueError(
            "Feature patient/CT identity mismatch; repair provenance before continuing"
        )
    specs = manifest.get("encoders")
    if not isinstance(specs, dict) or not set(specs) <= set(
        metadata["feature_dimensions"]
    ):
        raise ValueError("Unregistered feature encoder")
    banks, status, files = {}, {}, {}
    for bank in sorted(required):
        spec = specs.get(bank)
        if spec is None:
            status[bank] = "feature_bank_not_supplied"
            continue
        if spec.get("encoder_revision") != metadata["encoder_revisions"][bank]:
            raise ValueError("Feature encoder revision mismatch")
        path = Path(spec["path"])
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        if not path.exists():
            status[bank] = "feature_array_missing"
            continue
        if file_sha(path) != spec["sha256"]:
            raise ValueError("Feature checksum mismatch")
        files[bank] = {"path": str(path), "sha256": spec["sha256"]}
        try:
            vector = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        except (ValueError, OSError):
            status[bank] = "feature_array_unreadable"
            continue
        if (
            vector.shape != (metadata["feature_dimensions"][bank],)
            or not np.isfinite(vector).all()
        ):
            status[bank] = "feature_shape_or_values_invalid"
            continue
        banks[bank] = vector[None]
        status[bank] = "available"
    return (
        banks,
        status,
        {
            "manifest_path": str(manifest_path),
            "manifest_sha256": file_sha(manifest_path),
            "available": True,
            "files": files,
        },
    )


def predict(args):
    for path in [args.output, args.receipt]:
        if path.exists():
            raise FileExistsError("Choose fresh prediction and receipt paths")
    if args.output.resolve() == args.receipt.resolve():
        raise ValueError("Prediction and receipt paths must differ")
    lock = json.loads(args.lock.read_text())
    verify_artifact_lock(ROOT, lock)
    config = json.loads((ROOT / lock["protocol_path"]).read_text())
    cohort = json.loads(args.cohort_metadata.read_text())
    if args.synthetic_smoke:
        if (
            cohort.get("cohort_id") != "SYNTHETIC"
            or cohort.get("data_role") != "synthetic_engineering"
        ):
            raise ValueError("Synthetic mode requires an explicitly synthetic cohort")
    elif (
        config["status"] != "locked_for_external_evaluation"
        or config["pending_before_external_prediction"]
    ):
        raise ValueError("Finalize the draft protocol before real external prediction")
    elif cohort.get("data_role") != "external_evaluation" or not all(
        cohort.get(key) is True
        for key in [
            "source_patient_overlap_reviewed",
            "future_outcomes_sealed",
            "eligibility_predefined",
            "authorized_research_use",
        ]
    ):
        raise ValueError("Cohort provenance/outcome separation is incomplete")
    flow = read_source_flow(args.source_flow)
    verify_flow_independence(flow)
    rows = snapshot_rows(args.snapshots, config)
    validate_snapshot_flow(flow, rows)
    if flow[0]["cohort_id"] != cohort.get("cohort_id"):
        raise ValueError("Source flow and cohort metadata identities disagree")
    from predict_lung_monitor import verify_cached_text_input
    from predict_lung_research import support_report

    from lungct.dynamic_blend import DynamicBlend
    from lungct.flexible_trajectory_v3 import safe_record
    from lungct.multi_encoder_fusion import clinical_features
    from lungct.regularized_fusion import RegularizedFusionPredictor

    models = {
        name: RegularizedFusionPredictor.load(ROOT / path)
        for name, path in config["arms"].items()
    }
    required = set().union(
        *(set(model.candidate["banks"]) for model in models.values())
    )
    blend = DynamicBlend.load(ROOT / config["blend_checkpoint"])
    forecasts, receipts = [], []
    for row in rows:
        record = safe_record(baseline_record(row))
        manifest = Path(row["feature_manifest"])
        if not manifest.is_absolute():
            manifest = args.snapshots.parent / manifest
        manifest = manifest.resolve()
        banks, availability, receipt = load_banks(
            manifest, row, models[config["primary_arm"]].metadata, required
        )
        if "qwen_base_clinical" in banks:
            verify_cached_text_input(manifest, record, banks)
        history = [
            {"week": r["day"] / 7, "fvc_ml": r["fvc_ml"]} for r in row["history"]
        ]
        target = row["assessment_day"] + config["forecast_days"]
        values, status = {}, {}
        for name, model in models.items():
            absent = [bank for bank in model.candidate["banks"] if bank not in banks]
            if absent:
                values[name] = None
                status[name] = "required_bank_unavailable:" + ",".join(
                    f"{bank}={availability[bank]}" for bank in sorted(absent)
                )
                continue
            prior = model.slopes([record], banks)
            if bool(prior["clinical_fallback"][0]):
                raise RuntimeError(
                    "Unexpected fallback despite complete required inputs"
                )
            value = blend.predict(
                record,
                prior["slope_1000ml_per_year"][0],
                history,
                [target / 7],
                row["assessment_day"] / 7,
            )["mean_fvc_ml"][0]
            if not np.isfinite(value):
                raise RuntimeError("Model generated a nonfinite forecast")
            values[name], status[name] = value, "predicted"
        values["latest_fvc"] = max(row["history"], key=lambda r: r["day"])["fvc_ml"]
        status["latest_fvc"] = "predicted"
        forecasts.append(
            {
                "patient_id": row["patient_id"],
                "site_id": row["site_id"],
                "assessment_day": row["assessment_day"],
                "target_day": target,
                "predictions_ml": values,
                "arm_status": status,
                "training_reference_support": support_report(
                    ROOT / config["arms"][config["primary_arm"]],
                    clinical_features([record]),
                ),
            }
        )
        receipts.append({"patient_id": row["patient_id"], **receipt})
    payload = {
        "format_version": 2,
        "cohort_id": cohort["cohort_id"],
        "synthetic_engineering_only": args.synthetic_smoke,
        "created_utc": datetime.now(UTC).isoformat(),
        "predictions": forecasts,
        "features": receipts,
        "coverage": prediction_flow(flow, forecasts, config),
        "pre_outcome_primary_contrast": prediction_contrast_diagnostic(
            forecasts, config
        ),
        "artifact_lock_path": str(args.lock.resolve()),
        "artifact_lock_sha256": file_sha(args.lock),
        "future_outcome_values_read": 0,
        "clinical_use_validated": False,
    }
    for prefix, path in [
        ("snapshot", args.snapshots),
        ("source_flow", args.source_flow),
        ("cohort_metadata", args.cohort_metadata),
    ]:
        payload[prefix + "_path"] = str(path.resolve())
        payload[prefix + "_sha256"] = file_sha(path)
    write_new_json(args.output, payload)
    write_new_json(
        args.receipt,
        {
            "format_version": 2,
            "prediction_path": str(args.output.resolve()),
            "prediction_sha256": file_sha(args.output),
            "created_utc": datetime.now(UTC).isoformat(),
        },
    )
    print(
        json.dumps(
            {
                "source_people": len(flow),
                "eligible_people": payload["coverage"]["landmark_eligible_people"],
                "common_primary_forecasts": payload["coverage"][
                    "common_primary_forecasts"
                ],
                "future_outcome_values_read": 0,
                "synthetic_engineering_only": args.synthetic_smoke,
            }
        )
    )


def verify_prediction_receipt(path):
    receipt = json.loads(path.read_text())
    prediction = Path(receipt["prediction_path"])
    if (
        receipt.get("format_version") != 2
        or file_sha(prediction) != receipt["prediction_sha256"]
    ):
        raise ValueError("Locked predictions changed or have the wrong format")
    payload = json.loads(prediction.read_text())
    lock_path = Path(payload["artifact_lock_path"])
    if file_sha(lock_path) != payload["artifact_lock_sha256"]:
        raise ValueError("Artifact lock changed")
    lock = json.loads(lock_path.read_text())
    verify_artifact_lock(ROOT, lock)
    for prefix in ["snapshot", "source_flow", "cohort_metadata"]:
        if file_sha(payload[prefix + "_path"]) != payload[prefix + "_sha256"]:
            raise ValueError("Prediction input changed")
    for item in payload["features"]:
        if not item["available"]:
            continue
        if file_sha(item["manifest_path"]) != item["manifest_sha256"]:
            raise ValueError("Feature manifest changed")
        for feature in item["files"].values():
            if file_sha(feature["path"]) != feature["sha256"]:
                raise ValueError("Feature array changed")
    return payload, json.loads((ROOT / lock["protocol_path"]).read_text()), receipt


def analyze(payload, flow, outcomes, config):
    from lungct.fvc_calibration_v2 import continuous_fvc_diagnostics
    from lungct.fvc_missingness_v2 import paired_missingness_sensitivity

    forecasts = payload["predictions"]
    coverage = prediction_flow(flow, forecasts, config)
    primary, actuals, subconfig = paired_panel(forecasts, outcomes, config)
    result = {
        "coverage": coverage,
        "all_eligible_outcome_flow": full_outcome_flow(flow, outcomes, config),
        "primary": paired_metrics(primary, actuals, subconfig),
        "primary_missingness_sensitivity": paired_missingness_sensitivity(
            primary, actuals, subconfig
        )
        if primary
        else {"status": "no_common_primary_forecasts"},
        "primary_panel_calibration": {},
        "secondary_paired_comparisons": {},
        "clinical_use_validated": False,
        "equivalence_established": False,
    }
    for arm in [config["primary_arm"], config["reference_arm"]]:
        y, p, sites, _ = observed_arrays(primary, actuals, config, arm)
        result["primary_panel_calibration"][arm] = (
            continuous_fvc_diagnostics(
                y, p, sites=sites, **config["calibration_diagnostics"]
            )
            if len(y)
            else {"patients": 0, "status": "no_observed_primary_panel_outcomes"}
        )
    for comparison in config["secondary_contrasts"]:
        a, b = comparison
        paired, actual, secondary_config = paired_panel(
            forecasts, outcomes, config, a, b
        )
        result["secondary_paired_comparisons"][a + "_minus_" + b] = paired_metrics(
            paired, actual, secondary_config
        )
    return result


def evaluate(args):
    
    payload, config, receipt = verify_prediction_receipt(args.receipt)
    flow = read_source_flow(Path(payload["source_flow_path"]))
    outcomes = [
        json.loads(line)
        for line in args.outcomes.read_text().splitlines()
        if line.strip()
    ]
    result = analyze(payload, flow, outcomes, config)
    sensitivity = {
        **config,
        "outcome_window_days": config["sensitivity_outcome_window_days"],
    }
    result["timing_window_sensitivity"] = {
        "window_days": sensitivity["outcome_window_days"],
        "analysis": analyze(payload, flow, outcomes, sensitivity),
    }
    result.update(
        synthetic_engineering_only=payload["synthetic_engineering_only"],
        prediction_sha256=receipt["prediction_sha256"],
        outcome_sha256=file_sha(args.outcomes),
        created_utc=datetime.now(UTC).isoformat(),
    )
    write_new_json(args.output, result)
    print(
        json.dumps(
            {
                "eligible_people": result["coverage"]["landmark_eligible_people"],
                "paired_forecasts": result["coverage"]["common_primary_forecasts"],
                "paired_evaluable_people": result["primary"]["evaluable_patients"],
                "synthetic_engineering_only": payload["synthetic_engineering_only"],
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    default = ROOT / "configs/external_validation_protocol_v2.json"
    sub = commands.add_parser("freeze")
    sub.add_argument("--protocol", type=Path, default=default)
    sub.add_argument(
        "--parent-lock",
        type=Path,
        default=ROOT
        / "results/external_validation_preparation_v1/candidate_artifact_lock.json",
    )
    sub.add_argument("--output", type=Path, required=True)
    sub.set_defaults(run=freeze)
    sub = commands.add_parser("audit-inputs")
    sub.add_argument("--protocol", type=Path, default=default)
    for name in ["source-flow", "snapshots", "output"]:
        sub.add_argument(f"--{name}", type=Path, required=True)
    sub.set_defaults(run=audit)
    sub = commands.add_parser("predict")
    for name in [
        "lock",
        "source-flow",
        "snapshots",
        "cohort-metadata",
        "output",
        "receipt",
    ]:
        sub.add_argument(f"--{name}", type=Path, required=True)
    sub.add_argument("--synthetic-smoke", action="store_true")
    sub.set_defaults(run=predict)
    sub = commands.add_parser("evaluate")
    for name in ["receipt", "outcomes", "output"]:
        sub.add_argument(f"--{name}", type=Path, required=True)
    sub.set_defaults(run=evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
