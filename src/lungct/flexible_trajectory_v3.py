"""Fixed B8/T256 numerical layout for the frozen pretrained trajectory encoder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lungct.clinical_fusion import collate_fusion_inputs
from lungct.expanded_inputs import prepare_expanded_record
from lungct.flexible_trajectory import (
    FlexibleTrajectoryModel,  # noqa: F401
)
from lungct.flexible_trajectory import (
    load_flexible_model as load_flexible_model_v1,
)
from lungct.flexible_trajectory import (
    save_flexible_model as save_flexible_model_v1,
)
from lungct.flexible_trajectory_v2 import safe_record

INPUT_PROTOCOL = "validated_numeric_types_fixed_b8_t256_v3"
ENCODING_LAYOUT = "right_padded_text_256_batch_8_final_duplicates_discarded"


@torch.no_grad()
def encode_curve_records(
    model, tokenizer, records, batch_size=8, max_tokens=256, device=None, root=None
):
    if batch_size != 8 or max_tokens != 256:
        raise ValueError("V3 requires canonical batch_size=8 and max_tokens=256")
    parent = model.parent
    parent.eval()
    device = torch.device(device or next(parent.parameters()).device)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    cache = []
    for start in range(0, len(records), batch_size):
        selected = records[start : start + batch_size]
        count = len(selected)
        padded = selected + [selected[-1]] * (8 - count)
        safe = [safe_record(record) for record in padded]
        encoded = [
            prepare_expanded_record(record, tokenizer, max_tokens, root, parent)
            for record in safe
        ]
        batch = {
            key: value.to(device)
            for key, value in collate_fusion_inputs(encoded, pad).items()
        }
        text_width = batch["input_ids"].shape[1]
        if text_width > 256:
            raise ValueError("Text exceeded canonical256-token layout")
        batch["input_ids"] = torch.nn.functional.pad(
            batch["input_ids"], (0, 256 - text_width), value=pad
        )
        batch["attention_mask"] = torch.nn.functional.pad(
            batch["attention_mask"], (0, 256 - text_width), value=0
        )
        captured = []

        def capture(_module, inputs, target=captured):
            target.append(inputs[0].detach())

        hook = parent.query_fibrosis_head[0].register_forward_pre_hook(capture)
        try:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                outputs = parent(**batch)
        finally:
            hook.remove()
        if len(captured) != 1:
            raise ValueError("Expected one frozen numeric-query representation")
        query = captured[0].float().cpu().numpy()
        numeric = batch["numeric_features"].float().cpu().numpy()
        for i, record in enumerate(selected):
            cache.append(
                {
                    "patient_id": str(record["patient_id"]),
                    "task": record["task"],
                    "features": np.r_[query[i], numeric[i]],
                    "query_hidden": query[i],
                    "numeric_features": numeric[i],
                    "base_slope": float(outputs["fibrosis_slope_1000ml"][i]),
                    "copd_logit": float(outputs["copd_logit"][i]),
                    "ct_present_used": bool(batch["ct_present"][i]),
                }
            )
    return cache


def save_flexible_model(model, directory, parent_checkpoint):
    save_flexible_model_v1(model, directory, parent_checkpoint)
    path = Path(directory) / "model_config.json"
    config = json.loads(path.read_text())
    config.update(
        model_type="bounded_nodal_fvc_v3",
        input_protocol=INPUT_PROTOCOL,
        encoding_layout=ENCODING_LAYOUT,
        input_protocol_source_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        input_intake_source_sha256=hashlib.sha256(
            Path(__file__).with_name("flexible_trajectory_v2.py").read_bytes()
        ).hexdigest(),
    )
    path.write_text(json.dumps(config, indent=2) + "\n")


def load_flexible_model(directory, device="cpu", dtype=torch.bfloat16):
    config = json.loads((Path(directory) / "model_config.json").read_text())
    if (
        config.get("input_protocol") != INPUT_PROTOCOL
        or config.get("model_type") != "bounded_nodal_fvc_v3"
    ):
        raise ValueError("Expected the validated fixed-B8/T256 v3 input protocol")
    if config.get("encoding_layout") != ENCODING_LAYOUT:
        raise ValueError("Unexpected V3 encoding layout")
    for name, source in [
        ("input_protocol_source_sha256", Path(__file__)),
        (
            "input_intake_source_sha256",
            Path(__file__).with_name("flexible_trajectory_v2.py"),
        ),
    ]:
        if config.get(name) != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("V3 encoding or baseline intake implementation changed")
    return load_flexible_model_v1(directory, device, dtype)
