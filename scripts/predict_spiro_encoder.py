"""Embed baseline spirometry and run the frozen volume and obstruction heads."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from copd_curve_model import CKPT as V1, design, digest
from embed_spiro import EMBED, SHAPE, encode, load_encoder, summarize
from predict_copd_curves import curve_bank, predict as predict_v1
from predict_shared_lung import safe_input
from prepare_nhanes_copd import CYCLES
from prepare_spiro_pretraining import waveform
from prepare_spiro_transfer import AIR_FEATURES, airway
from spiro_transfer_model import embedded_table, head, load_context
from train_spiro_encoder import CHECKPOINT


def raw_inputs(raw, device):
    pid = raw["patient_id"]
    legacy = curve_bank(raw, pid, None)
    waves = []
    shapes = []
    for r in raw["maneuvers"]:
        if r["SPAACC"] != "Y":
            continue
        delta = np.fromstring(r["SPXRAW"], sep=",")
        if len(delta) != r["SPXPTS"] or not np.isfinite(delta).all():
            raise ValueError("Invalid waveform sample train")
        item = waveform(delta, r["SPAFACT"])
        if item is not None:
            w, s = item
            waves.append(w)
            shapes.append(s)
    if not waves:
        raise ValueError("At least one usable pre-bronchodilator waveform is required")
    z = encode(load_encoder(device), np.stack(waves), device)
    return pd.DataFrame(
        [summarize(z, np.stack(shapes))], columns=EMBED + SHAPE, index=[pid]
    ), legacy


def resolve_input(args, record):
    if args.curve_json:
        raw = json.loads(args.curve_json.read_text())
        if record and raw["patient_id"] != record["patient_id"]:
            raise ValueError("Waveform and clinical patient identifiers differ")
        features, legacy = raw_inputs(raw, args.device)
        return features, legacy, raw, None
    if not record:
        raise ValueError(
            "Selecting a CDC bank requires a clinical record with patient_id"
        )
    c = next(c for c in CYCLES if c["split"] == args.cdc_bank)
    pid = record["patient_id"]
    prefix = f"NHANES_{c['cycle'].replace('-', '_')}_"
    if not pid.startswith(prefix) or not pid[len(prefix) :].isdigit():
        raise ValueError("Patient does not belong to selected survey cycle")
    e = embedded_table(c["suffix"]).loc[[int(pid[len(prefix) :])]]
    e.index = [pid]
    return e, curve_bank(None, pid, args.cdc_bank), None, c


def main(args):
    record = json.loads(args.record_json.read_text()) if args.record_json else None
    e, legacy, raw, cycle = resolve_input(args, record)
    pid = e.index[0]
    result = {
        "patient_id": pid,
        "encoder_sha256": digest(CHECKPOINT / "encoder.pt"),
        "research_only": True,
    }
    if args.embedding_output:
        with args.embedding_output.open("xb") as f:
            np.save(f, e[EMBED].to_numpy(dtype=np.float32)[0], allow_pickle=False)
    volume = joblib.load(CHECKPOINT / "volume_probe.joblib").predict(e[EMBED])[0]
    result["waveform_probe"] = {
        name: float(v)
        for name, v in zip(["fev1_l", "fvc_l", "pre_ratio"], volume, strict=True)
    }
    if record is not None:
        if record["task"] != "copd":
            raise ValueError("Expected COPD clinical input")
        row, flags = safe_input(record)
        if row["features"]["smoking_status"] is None:
            row["features"]["smoking_status"] = "unknown"
        cov = (
            record.get("airway", {})
            if cycle is None
            else airway(cycle).reindex([pid]).iloc[0].to_dict()
        )
        if not set(cov).issubset(AIR_FEATURES):
            raise ValueError("Unknown airway feature")
        a = pd.DataFrame([cov], index=[pid], columns=AIR_FEATURES, dtype=float)
        if np.isinf(a).any(axis=None) or (a.feno_ppb.dropna() <= 0).any():
            raise ValueError("Invalid airway measurement")
        binary = a[AIR_FEATURES[1:]]
        if not (binary.isna() | binary.isin([0, 1])).all(axis=None):
            raise ValueError("Binary respiratory measures must be 0, 1 or missing")
        q = design([row], legacy).join(a).join(e)
        train, spec = load_context()
        if spec["v1_sha256"] != digest(V1 / "selection.json"):
            raise ValueError("Historical ensemble checkpoint mismatch")
        components = [
            head(train, q, k, True, args.device, args.threads)[0]
            for k in spec["head_order"]
        ]
        new = float(np.dot(components, spec["head_weights"]))
        old = predict_v1(record, raw, args.cdc_bank, args.device, args.threads)[
            "post_bd_obstruction_probability"
        ]
        w = spec["old_model_weight"]
        result.update(
            post_bd_obstruction_probability=w * old + (1 - w) * new,
            expanded_head_probability=new,
            previous_model_probability=old,
            support_flags=flags,
            airway_inputs_present=a.columns[a.notna().iloc[0]].tolist(),
            endpoint="post-bronchodilator FEV1/FVC below 0.70",
        )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as f:
            f.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record-json", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--curve-json", type=Path)
    group.add_argument("--cdc-bank", choices=["train", "validation", "test"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--embedding-output", type=Path)
    p.add_argument("--output", type=Path)
    main(p.parse_args())
