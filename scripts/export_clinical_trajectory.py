#!/usr/bin/env python3
"""Fit/export the clinical-only development reference without a new test claim."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from benchmark_encoders import ROOT, clinical, save, search, sha
from predict_lung_trajectory import load_slope_prior
from predict_osic_fvc import BASELINE_KEYS
from threadpoolctl import threadpool_limits

from lungct.trajectory import estimate_noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/encoder_benchmark_v2.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/encoder_benchmark/clinical_trajectory",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text())
    source_path = ROOT / "results/osic_forecast_20261114/cohort.json"
    cohort = json.loads(source_path.read_text())
    records = sorted(
        [
            record
            for record in cohort["records"]
            if cohort["patient_split"][record["patient_id"]] != "test"
        ],
        key=lambda record: record["patient_id"],
    )
    ids = [record["patient_id"] for record in records]
    old_test_ids = {
        patient for patient, split in cohort["patient_split"].items() if split == "test"
    }
    if len(ids) != 118 or len(set(ids)) != 118 or set(ids) & old_test_ids:
        raise ValueError("Unexpected development cohort or old-test overlap")
    preserved = ROOT / "results/encoder_benchmark/nested_development"
    preserved_paths = [
        preserved / name
        for name in (
            "selected_development_model.json",
            "selected_development_model.npz",
            "final_training_noise.json",
            "locked_config.json",
        )
    ]
    before = {str(path.relative_to(ROOT)): sha(path) for path in preserved_paths}
    covariates = np.asarray([clinical(record) for record in records], np.float64)
    indices = np.arange(len(records), dtype=int)
    with threadpool_limits(limits=2):
        fitted = search("clinical", None, covariates, records, indices, indices, config)
    scope = (
        "Clinical reference fit on all118developmentpatients; practical default after encoder comparison; "
        "not a new independent test or clinical validation"
    )
    state = {
        "clinical_mean": fitted["preprocessing"].mean_,
        "clinical_scale": fitted["preprocessing"].scale_,
        "coefficients": fitted["coefficients"],
    }
    if set(state) != {"clinical_mean", "clinical_scale", "coefficients"}:
        raise ValueError("Clinical reference unexpectedly includes image/PCA state")
    if not all(np.isfinite(value).all() for value in state.values()):
        raise ValueError("Nonfinite clinical reference parameters")
    if state["coefficients"].shape != (10,) or (state["clinical_scale"] <= 0).any():
        raise ValueError("Invalid clinical state layout")
    np.savez(output / "selected_development_model.npz", **state)
    selection = {
        key: fitted[key]
        for key in (
            "candidate",
            "clinical_penalty",
            "image_penalty",
            "inner_mae_ml",
            "dimensions",
        )
    }
    selection.update(bestalpha=fitted["clinical_penalty"], scope=scope)
    save(output / "selected_development_model.json", selection)
    locked = {
        **config,
        "candidate_scope": "clinical-only reference; no encoder reselection",
        "source_config_sha256": sha(args.config),
        "source_cohort_sha256": sha(source_path),
        "export_script_sha256": sha(__file__),
        "benchmark_script_sha256": sha(ROOT / "scripts/benchmark_encoders.py"),
        "trajectory_component_sha256": sha(ROOT / "src/lungct/trajectory.py"),
        "development_patients": len(records),
        "development_patient_ids": ids,
        "old_test_patients_used": 0,
        "candidate_dimensions": {"clinical": 0},
        "feature_receipts": {},
        "scope": scope,
    }
    save(output / "locked_config.json", locked)
    noise = estimate_noise(records)
    noise.update(
        process_noise=config["state_process_noise"],
        training_patient_ids=ids,
        scope="Fitted on118developmentpatients only; model-based intervals, not calibrated clinical uncertainty",
    )
    save(output / "final_training_noise.json", noise)
    save(
        output / "clinical_penalty_inner_search.json",
        {
            "scope": "Three-fold inner penalty selection on118developmentpatients; not outer evaluation",
            "validation_grid": fitted["validation_grid"],
            "selected_clinical_penalty": fitted["clinical_penalty"],
        },
    )
    
    direct = (
        np.column_stack(
            [fitted["preprocessing"].transform(covariates), np.ones(len(records))]
        )
        @ fitted["coefficients"]
        * 1000
    )
    replayed = np.asarray(
        [load_slope_prior(record, output)["slope_ml_per_year"] for record in records]
    )
    if not np.allclose(replayed, direct, atol=1e-9, rtol=1e-12):
        raise ValueError("Saved clinical reference prior does not round-trip")
    first = records[0]
    targets = sorted(first["targets"], key=lambda row: row["week"])
    if len(targets) < 2:
        raise ValueError("First development patient lacks two observed PFT updates")
    demo = {key: first[key] for key in BASELINE_KEYS}
    demo["updates"] = [
        {"week": row["week"], "fvc_ml": row["fvc_ml"]} for row in targets[:2]
    ]
    as_of = float(targets[1]["week"])
    demo["forecast_as_of_week"] = as_of
    save(output / "demo_input.json", demo)
    command = [
        sys.executable,
        str(ROOT / "scripts/predict_lung_trajectory.py"),
        "--record-json",
        str(output / "demo_input.json"),
        "--run-dir",
        str(output),
        "--weeks",
        str(as_of + 26),
        str(as_of + 52),
        "--as-of-week",
        str(as_of),
        "--output",
        str(output / "demo_output.json"),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads((output / "demo_output.json").read_text())
    if (
        result["candidate"] != "clinical"
        or result["known_pft_updates_used"] != 2
        or result["provenance"]["features"] is not None
        or not all(
            np.isfinite([row["mean_fvc_ml"], row["observation_sd_ml"]]).all()
            for row in result["predictions"]
        )
    ):
        raise ValueError("Clinical-only trajectory demo failed")
    after = {str(path.relative_to(ROOT)): sha(path) for path in preserved_paths}
    if before != after:
        raise ValueError("Preserved encoder-selection artifacts changed")
    files = [
        "selected_development_model.json",
        "selected_development_model.npz",
        "final_training_noise.json",
        "locked_config.json",
        "demo_input.json",
        "demo_output.json",
    ]
    audit = {
        "status": "passed",
        "created_utc": datetime.now(UTC).isoformat(),
        "scope": scope,
        "development_patients": 118,
        "old_test_outcomes_used": False,
        "clinical_candidate_only": True,
        "image_features_required": False,
        "coefficient_arrays_finite": True,
        "coefficient_shape": list(state["coefficients"].shape),
        "coefficient_constant_position": "last",
        "pca_present": False,
        "baseline_prior_roundtrip_patients": len(records),
        "maximum_prior_roundtrip_difference_ml_per_year": float(
            np.abs(replayed - direct).max()
        ),
        "in_sample_development_demo": True,
        "demo_patient_id": first["patient_id"],
        "demo_observed_updates": 2,
        "demo_features_used": False,
        "demo_command": command,
        "new_outer_evaluation_or_test_claim": False,
        "preserved_vision_artifacts_unchanged": True,
        "preserved_artifact_hashes": before,
        "artifact_hashes": {filename: sha(output / filename) for filename in files},
        "source_hashes": {
            "export_script": sha(__file__),
            "cohort": sha(source_path),
            "benchmark_config": sha(args.config),
            "benchmark_script": sha(ROOT / "scripts/benchmark_encoders.py"),
            "inference_script": sha(ROOT / "scripts/predict_lung_trajectory.py"),
            "trajectory_component": sha(ROOT / "src/lungct/trajectory.py"),
        },
    }
    save(output / "artifact_audit.json", audit)
    print(
        json.dumps(
            {
                "status": "passed",
                "candidate": "clinical",
                "development_patients": len(records),
                "clinical_penalty": fitted["clinical_penalty"],
                "inner_mae_ml": fitted["inner_mae_ml"],
                "scope": scope,
                "demo_used_observed_updates": 2,
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
