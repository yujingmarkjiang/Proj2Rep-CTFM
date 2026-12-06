'Versioned, validated numeric-type-preserving inputs for the frozen curve model.'

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from lungct.clinical_fusion import collate_fusion_inputs
from lungct.expanded_inputs import (
    comet_prompt,
    is_comet,
    is_tcga,
    prepare_expanded_record,
    tcga_prompt,
)
from lungct.flexible_trajectory import (
    FlexibleTrajectoryModel,  # noqa: F401
)
from lungct.flexible_trajectory import (
    load_flexible_model as load_flexible_model_v1,
)
from lungct.flexible_trajectory import (
    save_flexible_model as save_flexible_model_v1,
)

INPUT_PROTOCOL = "validated_numeric_type_preserving_v2"


def _restore_numeric_types(validated, original):
    """Preserve numeric representation only for an already allowed equal value."""
    for key in validated:
        value = original.get(key)
        accepted = validated[key]
        if (
            type(value) in (int, float)
            and type(accepted) in (int, float)
            and math.isfinite(value)
            and value == accepted
        ):
            validated[key] = value


def safe_record_v2(record):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from predict_lung_expanded import allowed_expanded_input
    from prepare_shared_lung import copd_prompt, fibrosis_prompt

    safe = allowed_expanded_input(record)[0]
    _restore_numeric_types(safe, record)
    if "features" in safe:
        _restore_numeric_types(safe["features"], record.get("features", {}))
    if is_comet(safe):
        safe["prompt"] = comet_prompt(safe)
    elif is_tcga(safe):
        if safe["cohort"] not in {"luad_tcga", "lusc_tcga", "TCGA_PFT"}:
            raise ValueError("Unsupported TCGA source cohort")
        safe["prompt"] = tcga_prompt(safe)
    else:
        safe["prompt"] = (
            fibrosis_prompt(safe) if safe["task"] == "fibrosis" else copd_prompt(safe)
        )
    return safe



safe_record = safe_record_v2


@torch.no_grad()
def encode_curve_records(
    model, tokenizer, records, batch_size=8, max_tokens=256, device=None, root=None
):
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
        safe = [safe_record_v2(record) for record in selected]
        encoded = [
            prepare_expanded_record(record, tokenizer, max_tokens, root, parent)
            for record in safe
        ]
        batch = {
            key: value.to(device)
            for key, value in collate_fusion_inputs(encoded, pad).items()
        }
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
    config.update(model_type="bounded_nodal_fvc_v2", input_protocol=INPUT_PROTOCOL)
    path.write_text(json.dumps(config, indent=2) + "\n")


def load_flexible_model(directory, device="cpu", dtype=torch.bfloat16):
    config = json.loads((Path(directory) / "model_config.json").read_text())
    if (
        config.get("input_protocol") != INPUT_PROTOCOL
        or config.get("model_type") != "bounded_nodal_fvc_v2"
    ):
        raise ValueError(
            "Expected the validated numeric-type-preserving v2 input protocol"
        )
    return load_flexible_model_v1(directory, device, dtype)
