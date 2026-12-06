#!/usr/bin/env python3
"""Baseline-only lung research inference with selected fusion and support flags."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from predict_flexible_trajectory import curve_forecasts, encode_single_record
from predict_lung_expanded import allowed_expanded_input

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.clinical_transport import ClinicalTransportModel, baseline_features
from lungct.expanded_inputs import is_comet
from lungct.flexible_trajectory_v3 import load_flexible_model, safe_record
from lungct.multi_encoder_fusion import clinical_features
from lungct.prediction_support import TrainingSupport, forecast_changes
from lungct.regularized_fusion import RegularizedFusionPredictor


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_feature_vectors(path, patient_id, metadata):
    """Require patient, encoder revision, shape and byte identity for each bank."""
    if path is None:
        return {}, {}
    path = Path(path)
    payload = json.loads(path.read_text())
    if str(payload["patient_id"]) != str(patient_id):
        raise ValueError("Feature arrays belong to a different patient")
    specs = payload["encoders"]
    dimensions = metadata["feature_dimensions"]
    revisions = metadata["encoder_revisions"]
    if not isinstance(specs, dict) or not set(specs).issubset(dimensions):
        raise ValueError("Feature manifest contains an unregistered encoder")
    arrays, receipts = {}, {}
    for bank, spec in specs.items():
        if spec is None:
            continue
        if spec.get("encoder_revision") != revisions[bank]:
            raise ValueError(f"Feature encoder revision mismatch: {bank}")
        source = Path(spec["path"])
        if not source.is_absolute():
            source = path.parent / source
        actual = file_sha(source)
        if actual != spec["sha256"]:
            raise ValueError(f"Feature checksum mismatch: {bank}")
        vector = np.asarray(np.load(source, allow_pickle=False), dtype=np.float32)
        if vector.shape != (dimensions[bank],) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid feature vector: {bank}")
        arrays[bank] = vector[None]
        receipts[bank] = {
            "path": str(source.resolve()),
            "sha256": actual,
            "encoder_revision": spec["encoder_revision"],
        }
    return arrays, receipts


def support_report(checkpoint, values):
    path = Path(checkpoint) / "training_support.json"
    receipt_path = Path(checkpoint) / "training_support_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        expected = receipt.get("support_sha256", receipt.get("training_support_sha256"))
        expected_source = receipt.get("support_module_sha256")
    else:
        cfg = json.loads((Path(checkpoint) / "model_config.json").read_text())
        metadata = cfg.get("metadata", {})
        expected = metadata.get("training_support_sha256")
        expected_source = metadata.get("training_support_source_sha256")
    if not path.exists():
        if expected is not None:
            raise ValueError("Pinned training support artifact is missing")
        return {"status": "training_reference_unavailable"}
    if expected is None or file_sha(path) != expected:
        raise ValueError("Training support artifact checksum changed or is absent")
    if (
        expected_source is None
        or file_sha(ROOT / "src/lungct/prediction_support.py") != expected_source
    ):
        raise ValueError("Training support implementation changed or is unpinned")
    return TrainingSupport.load(path).assess(values)[0]


def bound_text_manifest(metadata):
    bank = "qwen_base_clinical"
    source = metadata["source_receipts"][bank]
    manifest_path = ROOT / source["manifest_path"]
    if file_sha(manifest_path) != source["manifest_sha256"]:
        raise ValueError(
            "Foundation text manifest disagrees with the selected predictor"
        )
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("revision") != metadata["encoder_revisions"][bank]
        or manifest.get("features_dim") != metadata["feature_dimensions"][bank]
        or manifest.get("features_dim") != 4096
        or manifest.get("modality") != "baseline_clinical_text"
    ):
        raise ValueError("Foundation text revision, feature order or dimension changed")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/regularized_fusion_v2/selected_cv",
    )
    parser.add_argument(
        "--transport-checkpoint",
        type=Path,
        default=ROOT / "checkpoints/clinical_transport_v1/selected",
    )
    parser.add_argument(
        "--copd-checkpoint",
        type=Path,
        default=ROOT / "checkpoints/flexible_trajectory_v3/best_training",
    )
    parser.add_argument("--feature-manifest", type=Path)
    parser.add_argument("--weeks", nargs="+", type=float)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh inference output path")
    raw = json.loads(args.record_json.read_text())
    record = safe_record(raw)
    _, input_flags = allowed_expanded_input(raw)
    result = {
        "patient_id": record["patient_id"],
        "task": record["task"],
        "research_only": True,
        "support_flags": input_flags,
        "clinical_validation_established": False,
    }
    if record["task"] == "copd":
        if not torch.cuda.is_available() or not args.device.startswith("cuda"):
            raise RuntimeError("The shared pretrained COPD head requires a CUDA GPU")
        from transformers import AutoTokenizer

        model = load_flexible_model(args.copd_checkpoint, device=args.device)
        config = json.loads((args.copd_checkpoint / "model_config.json").read_text())
        parent_config = json.loads(
            (Path(config["parent_checkpoint"]) / "model_config.json").read_text()
        )
        tokenizer = AutoTokenizer.from_pretrained(
            parent_config["base_model"], local_files_only=True
        )
        output = encode_single_record(model, tokenizer, record, args.device)
        result.update(
            checkpoint=str(args.copd_checkpoint.resolve()),
            post_bd_obstruction_probability=float(
                torch.sigmoid(torch.tensor(output["copd_logit"]))
            ),
            copd_logit=output["copd_logit"],
            endpoint="Recorded post-BD FEV1/FVC<0.70; not a CT-based COPD diagnosis",
            probability_calibration="Uncalibrated for these weights",
            ct_image_branches_used=[],
        )
    else:
        if is_comet(record):
            checkpoint = args.transport_checkpoint
            predictor = ClinicalTransportModel.load(checkpoint)
            slope = float(predictor.slopes([record])[0])
            support_values = baseline_features([record])
            result.update(
                prediction_route="harmonized_clinical_transport",
                ct_image_branches_used=[],
                support_flags=input_flags
                + [
                    "OSIC-trained clinical model applied to COMET; retrospective cross-cohort replay"
                ],
            )
        else:
            checkpoint = args.checkpoint
            predictor = RegularizedFusionPredictor.load(checkpoint)
            banks, receipts = read_feature_vectors(
                args.feature_manifest, record["patient_id"], predictor.metadata
            )
            active = predictor.candidate["banks"]
            qwen = "qwen_base_clinical"
            if (
                qwen in active
                and qwen not in banks
                and all(bank in banks for bank in active if bank != qwen)
            ):
                if not torch.cuda.is_available() or not args.device.startswith("cuda"):
                    raise RuntimeError(
                        "Automatic foundation-text encoding requires CUDA"
                    )
                from lungct.foundation_text import FrozenClinicalTextEncoder

                manifest = bound_text_manifest(predictor.metadata)
                encoder = FrozenClinicalTextEncoder.from_manifest(
                    manifest, ROOT, args.device
                )
                banks[qwen] = encoder.encode([record])
                receipts[qwen] = {
                    "generated_from_allowed_baseline_only": True,
                    "supervised_adapters_used": False,
                }
            output = predictor.slopes([record], banks)
            slope = float(output["slope_1000ml_per_year"][0])
            support_values = clinical_features([record])
            used = [
                bank
                for bank in active
                if bank in banks and not output["clinical_fallback"][0]
            ]
            result.update(
                prediction_route="training_cv_regularized_fusion",
                selected_candidate=predictor.candidate,
                foundation_banks_used=used,
                ct_image_branches_used=[bank for bank in used if bank != qwen],
                clinical_fallback=bool(output["clinical_fallback"][0]),
                feature_receipts=receipts,
            )
            if output["clinical_fallback"][0]:
                result["support_flags"].append(
                    "Selected foundation bank unavailable; exact clinical fallback used"
                )
        forecasts = curve_forecasts(record, slope, [0, 0, 0, 0], args.weeks)
        for row in forecasts:
            row.pop("terminal_residual_held_constant")
        changes = forecast_changes(
            record["baseline_fvc_ml"], [r["mean_fvc_ml"] for r in forecasts]
        )
        for i, row in enumerate(forecasts):
            row["change_ml"] = changes["change_ml"][i]
            row["change_percent_of_baseline"] = changes["change_percent_of_baseline"][i]
        result.update(
            checkpoint=str(checkpoint.resolve()),
            annual_fvc_change_ml=slope * 1000,
            forecasts=forecasts,
            training_reference_support=support_report(checkpoint, support_values),
            uncertainty_status="No clinical prediction-interval calibration; support flags are descriptive",
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "task": record["task"]}))


if __name__ == "__main__":
    main()
