#!/usr/bin/env python3
"""Freeze candidates, audit snapshots, predict, then evaluate sealed outcomes."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lungct.external_validation import (
    baseline_record,
    file_sha,
    make_artifact_lock,
    paired_metrics,
    read_snapshots,
    snapshot_summary,
    verify_artifact_lock,
    write_new_json,
)


def exposed_ids(root):
    """Read the fixed ID-only ledger, never discover or open external outcomes."""
    path = Path(root) / "metadata/development_exposure_ids_v1.json"
    ledger = json.loads(path.read_text())
    if ledger.get("format_version") != 1 or not ledger.get("patient_ids"):
        raise ValueError("Invalid fixed development-exposure ledger")
    return set(ledger["patient_ids"])


def freeze(args):
    config = json.loads(args.protocol.read_text())
    paths = list((ROOT / "src/lungct").glob("*.py"))
    
    paths += list((ROOT / "scripts").glob("*.py"))
    paths += [
        ROOT / "scripts" / name
        for name in [
            "external_validation.py",
            "predict_lung_research.py",
            "predict_lung_monitor.py",
            "predict_flexible_trajectory.py",
            "predict_lung_expanded.py",
            "prepare_shared_lung.py",
            "encoder_qwen_clinical.py",
            "encoder_nv_reason.py",
            "encoder_glint.py",
            "nv_reason_ct_infer.py",
            "benchmark_encoders.py",
            "osic_features.py",
            "plan_external_validation.py",
        ]
    ]
    paths += [
        ROOT / "docs" / name
        for name in [
            "EXTERNAL_VALIDATION_PROTOCOL.md",
            "EXTERNAL_COHORT_DATA_DICTIONARY.md",
            "EXTERNAL_VALIDATION_PRECISION.md",
            "NPJ_DM_READINESS_GAPS.md",
            "DATA_AND_COHORT_STATISTICS.md",
        ]
    ]
    paths += [
        ROOT / "metadata/external_cohort_data_dictionary.csv",
        ROOT / "configs/external_validation_planning.json",
    ]
    paths += list((ROOT / "data/templates/external_fvc_v1").glob("*.csv"))
    for directory in [
        *config["arms"].values(),
        config["monitor_checkpoint"],
        config["blend_checkpoint"],
    ]:
        paths += [p for p in (ROOT / directory).rglob("*") if p.is_file()]
    for name in ["qwen_base_clinical", "nv_reason", "glint"]:
        paths.append(ROOT / f"results/encoder_benchmark/features/{name}/manifest.json")
    for directory in [
        "models/pretrained/qwen3_1_7b",
        "models/pretrained/nv_reason_ct",
        "models/pretrained/glint",
        "metadata/models_sources/glint",
    ]:
        paths += [
            p
            for p in (ROOT / directory).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts
        ]
    paths += [
        ROOT / "metadata/qwen_base_clinical_runtime.json",
        ROOT / "metadata/development_exposure_ids_v1.json",
        ROOT / "requirements.txt",
    ]
    lock = make_artifact_lock(ROOT, paths, args.protocol)
    lock.update(
        created_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        protocol_status=config["status"],
        external_outcomes_read=False,
    )
    write_new_json(args.output, lock)
    print(
        json.dumps(
            {
                "files_locked": len(lock["files"]),
                "protocol_status": config["status"],
                "external_outcomes_read": False,
            }
        )
    )


def audit(args):
    config = json.loads(args.protocol.read_text())
    rows = read_snapshots(args.snapshots, config, exposed_ids(ROOT))
    report = snapshot_summary(rows)
    report.update(
        snapshot_sha256=file_sha(args.snapshots),
        protocol_sha256=file_sha(args.protocol),
    )
    write_new_json(args.output, report)
    print(json.dumps(report))


def predict(args):
    
    lock = json.loads(args.lock.read_text())
    verify_artifact_lock(ROOT, lock)
    protocol_path = ROOT / lock["protocol_path"]
    config = json.loads(protocol_path.read_text())
    cohort = json.loads(args.cohort_metadata.read_text())
    synthetic = args.synthetic_smoke
    if synthetic:
        if (
            cohort.get("cohort_id") != "SYNTHETIC"
            or cohort.get("data_role") != "synthetic_engineering"
        ):
            raise ValueError(
                "Synthetic smoke mode accepts only an explicitly synthetic cohort"
            )
    else:
        if (
            config["status"] != "locked_for_external_evaluation"
            or config["pending_before_external_prediction"]
        ):
            raise ValueError(
                "Finalize the draft clinical/cohort protocol before external prediction"
            )
        if cohort.get("data_role") != "external_evaluation" or not all(
            cohort.get(k) is True
            for k in [
                "source_patient_overlap_reviewed",
                "future_outcomes_sealed",
                "eligibility_predefined",
                "authorized_research_use",
            ]
        ):
            raise ValueError("Cohort provenance and outcome separation are incomplete")
    rows = read_snapshots(args.snapshots, config, exposed_ids(ROOT))
    if any(row["cohort_id"] != cohort.get("cohort_id") for row in rows):
        raise ValueError("Snapshot and cohort metadata identities differ")
    from predict_lung_monitor import verify_cached_text_input
    from predict_lung_research import read_feature_vectors

    from lungct.dynamic_blend import DynamicBlend
    from lungct.flexible_trajectory_v3 import safe_record
    from lungct.regularized_fusion import RegularizedFusionPredictor

    models = {
        name: RegularizedFusionPredictor.load(ROOT / path)
        for name, path in config["arms"].items()
    }
    blend = DynamicBlend.load(ROOT / config["blend_checkpoint"])
    predictions, receipts = [], []
    for row in rows:
        record = safe_record(baseline_record(row))
        manifest = Path(row["feature_manifest"])
        if not manifest.is_absolute():
            manifest = args.snapshots.parent / manifest
        manifest = manifest.resolve()
        bank_metadata = models[config["primary_arm"]].metadata
        banks, feature_receipts = read_feature_vectors(
            manifest, row["patient_id"], bank_metadata
        )
        feature_config = json.loads(manifest.read_text())
        if (
            feature_config.get("source_volume_sha256")
            != row["ct"]["source_volume_sha256"]
        ):
            raise ValueError("CT features are not bound to the snapshot source volume")
        verify_cached_text_input(manifest, record, banks)
        history = [
            {"week": v["day"] / 7, "fvc_ml": v["fvc_ml"]} for v in row["history"]
        ]
        target_day = row["assessment_day"] + config["forecast_days"]
        values = {}
        for name, model in models.items():
            prior = model.slopes([record], banks)
            if bool(prior["clinical_fallback"][0]):
                raise ValueError(
                    "A required bank is missing; no silent fallback in paired evaluation"
                )
            values[name] = blend.predict(
                record,
                prior["slope_1000ml_per_year"][0],
                history,
                [target_day / 7],
                row["assessment_day"] / 7,
            )["mean_fvc_ml"][0]
        values["latest_fvc"] = max(row["history"], key=lambda v: v["day"])["fvc_ml"]
        predictions.append(
            {
                "patient_id": row["patient_id"],
                "site_id": row["site_id"],
                "assessment_day": row["assessment_day"],
                "target_day": target_day,
                "predictions_ml": values,
            }
        )
        receipts.append(
            {
                "patient_id": row["patient_id"],
                "manifest_path": str(manifest),
                "manifest_sha256": file_sha(manifest),
                "feature_files": feature_receipts,
            }
        )
    output = {
        "format_version": 1,
        "cohort_id": cohort["cohort_id"],
        "synthetic_engineering_only": synthetic,
        "created_utc": datetime.now(UTC).isoformat(),
        "predictions": predictions,
        "snapshot_path": str(args.snapshots.resolve()),
        "snapshot_sha256": file_sha(args.snapshots),
        "cohort_metadata_path": str(args.cohort_metadata.resolve()),
        "cohort_metadata_sha256": file_sha(args.cohort_metadata),
        "artifact_lock_path": str(args.lock.resolve()),
        "artifact_lock_sha256": file_sha(args.lock),
        "features": receipts,
        "future_outcome_values_read": 0,
        "clinical_use_validated": False,
    }
    write_new_json(args.output, output)
    write_new_json(
        args.receipt,
        {
            "prediction_path": str(args.output.resolve()),
            "prediction_sha256": file_sha(args.output),
            "created_utc": datetime.now(UTC).isoformat(),
            "synthetic_engineering_only": synthetic,
        },
    )
    print(
        json.dumps(
            {
                "forecast_patients": len(predictions),
                "synthetic_engineering_only": synthetic,
                "future_outcome_values_read": 0,
            }
        )
    )


def evaluate(args):
    
    receipt = json.loads(args.receipt.read_text())
    prediction_path = Path(receipt["prediction_path"])
    if file_sha(prediction_path) != receipt["prediction_sha256"]:
        raise ValueError("Locked predictions changed before outcome evaluation")
    payload = json.loads(prediction_path.read_text())
    lock_path = Path(payload["artifact_lock_path"])
    if file_sha(lock_path) != payload["artifact_lock_sha256"]:
        raise ValueError("Artifact lock changed")
    lock = json.loads(lock_path.read_text())
    verify_artifact_lock(ROOT, lock)
    for prefix in ["snapshot", "cohort_metadata"]:
        if file_sha(payload[f"{prefix}_path"]) != payload[f"{prefix}_sha256"]:
            raise ValueError("Prediction input changed")
    for item in payload["features"]:
        if file_sha(item["manifest_path"]) != item["manifest_sha256"]:
            raise ValueError("Feature manifest changed")
        for feature in item["feature_files"].values():
            if file_sha(feature["path"]) != feature["sha256"]:
                raise ValueError("Feature array changed")
    config = json.loads((ROOT / lock["protocol_path"]).read_text())
    outcomes = [
        json.loads(line)
        for line in args.outcomes.read_text().splitlines()
        if line.strip()
    ]
    result = paired_metrics(payload["predictions"], outcomes, config)
    sensitivity = {
        **config,
        "outcome_window_days": config["sensitivity_outcome_window_days"],
    }
    result["timing_window_sensitivity"] = {
        "window_days": sensitivity["outcome_window_days"],
        "analysis": paired_metrics(payload["predictions"], outcomes, sensitivity),
    }
    result.update(
        synthetic_engineering_only=payload["synthetic_engineering_only"],
        prediction_sha256=receipt["prediction_sha256"],
        outcome_sha256=file_sha(args.outcomes),
        protocol_sha256=file_sha(ROOT / lock["protocol_path"]),
    )
    write_new_json(args.output, result)
    print(
        json.dumps(
            {
                "evaluable_patients": result["evaluable_patients"],
                "synthetic_engineering_only": payload["synthetic_engineering_only"],
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    default = ROOT / "configs/external_validation_protocol_v1.json"
    sub = commands.add_parser("freeze")
    sub.add_argument("--protocol", type=Path, default=default)
    sub.add_argument("--output", type=Path, required=True)
    sub.set_defaults(run=freeze)
    sub = commands.add_parser("audit-inputs")
    sub.add_argument("--protocol", type=Path, default=default)
    sub.add_argument("--snapshots", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    sub.set_defaults(run=audit)
    sub = commands.add_parser("predict")
    for name in ["lock", "snapshots", "cohort-metadata", "output", "receipt"]:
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
