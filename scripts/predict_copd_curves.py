"""Predict post-BD obstruction from one target-free NHANES-format clinical record."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from copd_curve_model import ARMS, CKPT, design, digest, load_checkpoint, predict_arm
from predict_shared_lung import safe_input
from prepare_copd_curves import BANK, CURVE_COLUMNS, summarize_group


def curve_bank(raw, patient, split):
    if split is not None:
        if raw is not None:
            raise ValueError("Supply raw maneuvers or select a prepared CDC bank")
        path = BANK / f"{split}.csv"
        bank = pd.read_csv(path, index_col="patient_id", float_precision="round_trip")
        if patient not in bank.index:
            raise ValueError("Patient missing from requested CDC bank")
        return bank.loc[[patient], CURVE_COLUMNS]
    if not raw:
        return pd.DataFrame(columns=CURVE_COLUMNS, dtype=float)
    if raw["patient_id"] != patient:
        raise ValueError("Curve and clinical record belong to different patients")
    accepted = []
    for row in raw["maneuvers"]:
        if row["SPATTYPE"] != "Pre":
            raise ValueError("Only pre-bronchodilator maneuvers can be supplied")
        if row["SPAACC"] not in ("Y", "N"):
            raise ValueError("Invalid maneuver acceptability flag")
        if row["SPAACC"] == "Y":
            accepted.append((row["SPXRAW"], row["SPXPTS"], row["SPAFACT"]))
    summary = summarize_group((0, accepted))
    if summary is None:
        return pd.DataFrame(columns=CURVE_COLUMNS, dtype=float)
    return pd.DataFrame([summary[1:]], columns=CURVE_COLUMNS, index=[patient])


def predict(record, curves=None, split=None, device="cpu", threads=1):
    if record["task"] != "copd":
        raise ValueError("The waveform model requires a COPD clinical input record")
    row, flags = safe_input(record)
    if row["features"]["smoking_status"] is None:
        row["features"]["smoking_status"] = "unknown"
    patient = row["patient_id"]
    bank = curve_bank(curves, patient, split)
    q = design([row], bank)
    cfg, train, post = load_checkpoint()
    route = "curve" if q[CURVE_COLUMNS].notna().all(axis=1).iloc[0] else "clinical"
    weights = cfg["weights"][route]
    probability = sum(
        weight * float(predict_arm(arm, train, post, q, device, threads)[0])
        for arm, weight in zip(ARMS, weights, strict=True)
        if weight > 1e-12
    )
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid obstruction probability")
    return {
        "patient_id": patient,
        "task": "copd",
        "research_only": True,
        "prediction_route": route,
        "post_bd_obstruction_probability": probability,
        "endpoint": "Measured post-BD FEV1/FVC < 0.70",
        "support_flags": flags,
        "checkpoint_sha256": digest(CKPT / "selection.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-json", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--curve-json",
        type=Path,
        help="Patient-bound baseline maneuvers, CDC sample units and fields",
    )
    group.add_argument("--cdc-bank", choices=["train", "validation", "test"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rec = json.loads(args.record_json.read_text())
    raw = None if args.curve_json is None else json.loads(args.curve_json.read_text())
    result = predict(rec, raw, args.cdc_bank, args.device, args.threads)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as out:
            out.write(payload + "\n")
    else:
        print(payload)
