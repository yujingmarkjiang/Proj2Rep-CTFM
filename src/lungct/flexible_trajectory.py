"""Frozen pretrained encoder with a bounded, baseline-anchored FVC curve head."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lungct.clinical_fusion import collate_fusion_inputs, load_fusion_model
from lungct.expanded_inputs import prepare_expanded_record

DEFAULT_KNOTS = (0.25, 0.5, 0.75, 1.0)


def _check_knots(knots):
    values = np.asarray(knots, float)
    if (
        values.ndim != 1
        or len(values) < 1
        or not np.isfinite(values).all()
        or values[0] <= 0
        or not (np.diff(values) > 0).all()
    ):
        raise ValueError("Curve knots must be finite, positive and strictly increasing")
    return tuple(float(x) for x in values)


def trajectory_basis(elapsed_years, knots=DEFAULT_KNOTS):
    'Linear nodal basis with zero at baseline and constant last level beyond knots.'
    knots = _check_knots(knots)
    times = torch.as_tensor(elapsed_years)
    if not times.is_floating_point():
        times = times.float()
    if not torch.isfinite(times).all() or (times < 0).any():
        raise ValueError("Elapsed times must be finite and nonnegative")
    columns = []
    for j, center in enumerate(knots):
        previous = 0 if j == 0 else knots[j - 1]
        rising = ((times - previous) / (center - previous)).clamp(0, 1)
        if j == len(knots) - 1:
            column = rising
        else:
            falling = ((knots[j + 1] - times) / (knots[j + 1] - center)).clamp(0, 1)
            column = torch.where(times <= center, rising, falling)
        columns.append(column)
    return torch.stack(columns, dim=-1)


def forecast_fvc(
    baseline_fvc_ml, slope_1000ml, coefficients, elapsed_years, knots=DEFAULT_KNOTS
):
    """Forecast actual requested times; coefficients are nodal deviations in liters."""
    if torch.is_tensor(coefficients):
        coefs = coefficients
        times = torch.as_tensor(elapsed_years, device=coefs.device, dtype=coefs.dtype)
    else:
        times = torch.as_tensor(elapsed_years)
        if not times.is_floating_point():
            times = times.float()
        coefs = torch.as_tensor(coefficients, device=times.device, dtype=times.dtype)
    if (
        coefs.ndim < 1
        or coefs.shape[-1] != len(knots)
        or not torch.isfinite(coefs).all()
    ):
        raise ValueError("Need one finite deviation coefficient per curve knot")
    basis = trajectory_basis(times, knots)
    
    if coefs.ndim == times.ndim:
        coefs = coefs.unsqueeze(-2)
    baseline = torch.as_tensor(baseline_fvc_ml, device=times.device, dtype=times.dtype)
    slope = torch.as_tensor(slope_1000ml, device=times.device, dtype=times.dtype)
    if not torch.isfinite(baseline).all() or not torch.isfinite(slope).all():
        raise ValueError("Finite baseline and parent slope required")
    if baseline.ndim == times.ndim - 1:
        baseline = baseline.unsqueeze(-1)
    if slope.ndim == times.ndim - 1:
        slope = slope.unsqueeze(-1)
    return baseline + 1000 * (slope * times + (coefs * basis).sum(-1))


class FlexibleTrajectoryModel(nn.Module):
    def __init__(
        self, parent, knots=DEFAULT_KNOTS, curve_hidden=64, max_correction_liters=2.0
    ):
        super().__init__()
        self.parent = parent.requires_grad_(False).eval()
        self.knots = _check_knots(knots)
        if (
            curve_hidden < 1
            or not np.isfinite(max_correction_liters)
            or max_correction_liters <= 0
        ):
            raise ValueError("Positive head width and correction bound required")
        self.max_correction_liters = float(max_correction_liters)
        self.curve_hidden = int(curve_hidden)
        self.feature_dim = int(parent.hidden_size) + 32
        self.curve_head = nn.Sequential(
            nn.Linear(self.feature_dim, curve_hidden),
            nn.Tanh(),
            nn.Linear(curve_hidden, len(self.knots)),
        )
        nn.init.zeros_(self.curve_head[-1].weight)
        nn.init.zeros_(self.curve_head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def coefficients_from_features(self, features):
        if (
            features.ndim != 2
            or features.shape[-1] != self.feature_dim
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Finite cached language/numeric features required")
        values = features.to(next(self.curve_head.parameters()))
        return self.max_correction_liters * torch.tanh(self.curve_head(values))

    def forward(self, features):
        return self.coefficients_from_features(features)

    def forecast(self, baseline_fvc_ml, slope_1000ml, features, elapsed_years):
        return forecast_fvc(
            baseline_fvc_ml, slope_1000ml, self(features), elapsed_years, self.knots
        )


def _safe_record(record):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from predict_lung_expanded import allowed_expanded_input

    return allowed_expanded_input(record)[0]


@torch.no_grad()
def encode_curve_records(
    model, tokenizer, records, batch_size=8, max_tokens=256, device=None, root=None
):
    """Run the existing frozen parent once per record; cache no outcome fields."""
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
        safe = [_safe_record(r) for r in selected]
        encoded = [
            prepare_expanded_record(r, tokenizer, max_tokens, root, parent)
            for r in safe
        ]
        batch = {
            k: v.to(device) for k, v in collate_fusion_inputs(encoded, pad).items()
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
                output = parent(**batch)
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
                    "features": np.concatenate((query[i], numeric[i])),
                    "query_hidden": query[i],
                    "numeric_features": numeric[i],
                    "base_slope": float(output["fibrosis_slope_1000ml"][i]),
                    "copd_logit": float(output["copd_logit"][i]),
                    "ct_present_used": bool(batch["ct_present"][i]),
                }
            )
    return cache


def checkpoint_identity(directory):
    directory = Path(directory).resolve()
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                result[str(path.relative_to(directory))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return result


def save_flexible_model(model, directory, parent_checkpoint):
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            k: v.detach().contiguous().cpu()
            for k, v in model.curve_head.state_dict().items()
        },
        str(directory / "curve_head.safetensors"),
    )
    config = {
        "model_type": "bounded_nodal_fvc_v1",
        "parent_checkpoint": str(Path(parent_checkpoint).resolve()),
        "parent_checkpoint_sha256": checkpoint_identity(parent_checkpoint),
        "knots_years": list(model.knots),
        "max_correction_liters": model.max_correction_liters,
        "curve_hidden": model.curve_hidden,
        "feature_dim": model.feature_dim,
        "basis": "piecewise_linear_nodal_with_baseline_zero_and_constant_terminal_residual",
        "beyond_last_knot": "unsupported_extrapolation; residual held constant, parent slope continues",
        "clinical_validation": False,
    }
    (directory / "model_config.json").write_text(json.dumps(config, indent=2) + "\n")


def load_flexible_model(directory, device="cpu", dtype=torch.bfloat16):
    from safetensors.torch import load_file

    directory = Path(directory)
    config = json.loads((directory / "model_config.json").read_text())
    if (
        checkpoint_identity(config["parent_checkpoint"])
        != config["parent_checkpoint_sha256"]
    ):
        raise ValueError("Frozen parent checkpoint changed")
    parent = load_fusion_model(config["parent_checkpoint"], device=device, dtype=dtype)
    model = FlexibleTrajectoryModel(
        parent,
        config["knots_years"],
        config["curve_hidden"],
        config["max_correction_liters"],
    )
    model.curve_head.load_state_dict(
        load_file(str(directory / "curve_head.safetensors")), strict=True
    )
    return model.to(device).eval()
