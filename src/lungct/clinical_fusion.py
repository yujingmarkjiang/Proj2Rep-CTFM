'Warm-started pretrained lung model with an exact numeric decision query.'

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lungct.shared_llm import (
    SharedLungLLM,
    collate_inputs,
    load_shared_model,
    prepare_record_inputs,
    save_shared_model,
)

NUMERIC_NAMES = (
    "age_years",
    "female",
    "smoking_never",
    "smoking_former",
    "smoking_current",
    "fvc_ml",
    "fev1_ml",
    "fev1_fvc",
    "pef_ml_s",
    "fef257_ml_s",
    "height_cm",
    "bmi",
    "fvc_percent_predicted",
    "baseline_week",
    "landmark_week",
)


def clinical_numeric_raw(record):
    """Read only baseline/pre-test fields; absent modalities remain missing."""
    values = dict.fromkeys(NUMERIC_NAMES, np.nan)
    if record["task"] == "fibrosis":
        smoking = record["baseline_smoking_status"]
        if smoking not in {"Never smoked", "Ex-smoker", "Currently smokes"}:
            raise ValueError("Unsupported fibrosis smoking category")
        if record["baseline_sex"] not in {"Male", "Female"}:
            raise ValueError("Unsupported fibrosis sex category")
        values.update(
            age_years=record["baseline_age"],
            female=float(record["baseline_sex"] == "Female"),
            smoking_never=float(smoking == "Never smoked"),
            smoking_former=float(smoking == "Ex-smoker"),
            smoking_current=float(smoking == "Currently smokes"),
            fvc_ml=record["baseline_fvc_ml"],
            fvc_percent_predicted=record["baseline_percent"],
            baseline_week=record["baseline_week"],
            landmark_week=record["landmark_week"],
        )
    elif record["task"] == "copd":
        f = record["features"]
        smoking = f.get("smoking_status")
        if smoking not in {"never", "former", "current", "unknown", None}:
            raise ValueError("Unsupported COPD smoking category")
        for key in ["age_years", "female", "height_cm", "bmi"]:
            values[key] = f.get(key)
        for output, source in [
            ("fvc_ml", "pre_fvc_ml"),
            ("fev1_ml", "pre_fev1_ml"),
            ("fev1_fvc", "pre_fev1_fvc"),
            ("pef_ml_s", "pre_pef_ml_s"),
            ("fef257_ml_s", "pre_fef257_ml_s"),
        ]:
            values[output] = f.get(source)
        if smoking in {"never", "former", "current"}:
            values.update(
                smoking_never=float(smoking == "never"),
                smoking_former=float(smoking == "former"),
                smoking_current=float(smoking == "current"),
            )
    else:
        raise ValueError("Task must be fibrosis or copd")
    result = np.asarray(
        [np.nan if values[k] is None else values[k] for k in NUMERIC_NAMES], float
    )
    if np.isinf(result).any():
        raise ValueError("Clinical numbers cannot be infinite")
    return result


def fit_numeric_state(train_records):
    if not train_records:
        raise ValueError("Numeric preprocessing needs training patients")
    ids = [str(r["patient_id"]) for r in train_records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training patient IDs")
    if any(r.get("split", "train") != "train" for r in train_records):
        raise ValueError("Numeric preprocessing fits only training records")
    tasks = {}
    for task in ["fibrosis", "copd"]:
        rows = [clinical_numeric_raw(r) for r in train_records if r["task"] == task]
        if not rows:
            raise ValueError("Both tasks need training patients")
        raw = np.stack(rows)
        median = np.asarray(
            [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in raw.T]
        )
        filled = np.where(np.isnan(raw), median, raw)
        scale = filled.std(0)
        scale[scale < 1e-8] = 1
        tasks[task] = {
            "median": median.tolist(),
            "mean": filled.mean(0).tolist(),
            "scale": scale.tolist(),
            "training_patients": len(rows),
        }
    return {
        "format_version": 1,
        "feature_names": list(NUMERIC_NAMES),
        "input_dim": 32,
        "train_patient_ids": ids,
        "fit_scope": "training-only, separately within each task",
        "tasks": tasks,
        "missing_indicator": "1=missing; all-missing task columns imputed0 with scale1",
    }


def numeric_vector(record, state):
    if state["feature_names"] != list(NUMERIC_NAMES):
        raise ValueError("Numeric feature order mismatch")
    raw = clinical_numeric_raw(record)
    task = record["task"]
    fitted = state["tasks"][task]
    missing = np.isnan(raw)
    x = (np.where(missing, fitted["median"], raw) - fitted["mean"]) / fitted["scale"]
    vector = np.r_[
        x, missing.astype(float), float(task == "fibrosis"), float(task == "copd")
    ].astype(np.float32)
    if vector.shape != (32,) or not np.isfinite(vector).all():
        raise ValueError("Invalid numeric clinical vector")
    return vector


class ClinicalFusionLLM(SharedLungLLM):
    """Existing language model plus a numeric query and additive task corrections."""

    def __init__(
        self,
        backbone,
        numeric_state,
        query_hidden=64,
        fusion_head_hidden=16,
        query_enabled=True,
        skip_enabled=True,
        freeze_original_tasks=False,
        **architecture,
    ):
        super().__init__(backbone, **architecture)
        self.numeric_state = numeric_state
        self.freeze_original_tasks = bool(freeze_original_tasks)
        self.fusion_config = {
            "query_hidden": query_hidden,
            "fusion_head_hidden": fusion_head_hidden,
            "query_enabled": query_enabled,
            "skip_enabled": skip_enabled,
            "freeze_original_tasks": bool(freeze_original_tasks),
        }
        self.numeric_projector = nn.Sequential(
            nn.Linear(32, query_hidden),
            nn.GELU(),
            nn.Linear(query_hidden, self.hidden_size),
        )
        self.numeric_query = nn.Parameter(torch.randn(self.hidden_size) * 0.02)

        def query_head():
            return nn.Sequential(
                nn.LayerNorm(self.hidden_size),
                nn.Linear(self.hidden_size, fusion_head_hidden),
                nn.GELU(),
                nn.Linear(fusion_head_hidden, 1),
            )

        def numeric_skip():
            return nn.Sequential(
                nn.Linear(32, fusion_head_hidden),
                nn.GELU(),
                nn.Linear(fusion_head_hidden, 1),
            )

        self.query_fibrosis_head, self.query_copd_head = query_head(), query_head()
        self.numeric_fibrosis_skip, self.numeric_copd_skip = (
            numeric_skip(),
            numeric_skip(),
        )
        for head in [
            self.query_fibrosis_head,
            self.query_copd_head,
            self.numeric_fibrosis_skip,
            self.numeric_copd_skip,
        ]:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        if not query_enabled:
            for module in [
                self.numeric_projector,
                self.query_fibrosis_head,
                self.query_copd_head,
            ]:
                module.requires_grad_(False)
            self.numeric_query.requires_grad_(False)
        if not skip_enabled:
            self.numeric_fibrosis_skip.requires_grad_(False)
            self.numeric_copd_skip.requires_grad_(False)
        if self.freeze_original_tasks:
            for module in [self.projector, self.fibrosis_head, self.copd_head]:
                module.requires_grad_(False)
            self.missing_ct_prefix.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_original_tasks:
            self.fibrosis_head.eval()
            self.copd_head.eval()
        return self

    def forward(
        self,
        input_ids,
        attention_mask,
        ct_features,
        ct_present,
        fibrosis_prior=None,
        copd_prior=None,
        numeric_features=None,
    ):
        if (
            numeric_features is None
            or numeric_features.shape != (len(input_ids), 32)
            or not torch.isfinite(numeric_features).all()
        ):
            raise ValueError(
                "Need finite [batch,32] baseline/pre-test numeric features"
            )
        inputs = self.prepare_inputs(input_ids, attention_mask, ct_features, ct_present)
        original_mask = inputs["attention_mask"]
        numeric = numeric_features.to(next(self.numeric_projector.parameters()))
        query = (self.numeric_projector(numeric) + self.numeric_query).to(
            inputs["inputs_embeds"]
        )
        inputs["inputs_embeds"] = torch.cat(
            (inputs["inputs_embeds"], query[:, None]), dim=1
        )
        inputs["attention_mask"] = torch.cat(
            (
                original_mask,
                torch.ones(
                    len(input_ids),
                    1,
                    dtype=original_mask.dtype,
                    device=original_mask.device,
                ),
            ),
            dim=1,
        )
        inputs["position_ids"] = inputs["attention_mask"].cumsum(-1) - 1
        inputs["position_ids"].masked_fill_(inputs["attention_mask"] == 0, 0)
        hidden = self.backbone(
            **inputs, use_cache=False, return_dict=True
        ).last_hidden_state
        positions = torch.arange(original_mask.shape[1], device=hidden.device)[
            None
        ].expand(len(hidden), -1)
        last_text = positions.masked_fill(~original_mask.bool(), -1).max(1).values
        dtype = next(self.fibrosis_head.parameters()).dtype
        original = hidden[
            torch.arange(len(hidden), device=hidden.device), last_text
        ].to(dtype)
        query_hidden = hidden[:, -1].to(dtype)
        original_fvc = self.fibrosis_head(original).squeeze(-1).float()
        original_copd = self.copd_head(original).squeeze(-1).float()
        
        query_fvc = self.query_fibrosis_head(query_hidden).squeeze(-1).float() * int(
            self.fusion_config["query_enabled"]
        )
        query_copd = self.query_copd_head(query_hidden).squeeze(-1).float() * int(
            self.fusion_config["query_enabled"]
        )
        skip_fvc = self.numeric_fibrosis_skip(numeric).squeeze(-1).float() * int(
            self.fusion_config["skip_enabled"]
        )
        skip_copd = self.numeric_copd_skip(numeric).squeeze(-1).float() * int(
            self.fusion_config["skip_enabled"]
        )
        residual_fvc, residual_copd = (
            original_fvc + query_fvc + skip_fvc,
            original_copd + query_copd + skip_copd,
        )
        if self.clinical_prior_mode != "none":
            if fibrosis_prior is None or copd_prior is None:
                raise ValueError("Fixed numerical prior tensors are required")
            if (
                fibrosis_prior.shape != residual_fvc.shape
                or copd_prior.shape != residual_copd.shape
                or not torch.isfinite(fibrosis_prior).all()
                or not torch.isfinite(copd_prior).all()
            ):
                raise ValueError("Fixed priors must be finite per-patient scalars")
            fvc, copd = (
                residual_fvc + fibrosis_prior.to(residual_fvc),
                residual_copd + copd_prior.to(residual_copd),
            )
        else:
            fvc, copd = residual_fvc, residual_copd
        return {
            "fibrosis_slope_1000ml": fvc,
            "copd_logit": copd,
            "fibrosis_residual_1000ml": residual_fvc,
            "copd_residual_logit": residual_copd,
            "fibrosis_numeric_query_correction": query_fvc + skip_fvc,
            "copd_numeric_query_correction": query_copd + skip_copd,
        }


def configure_fusion_training(model, freeze_adapter=False, freeze_original_tasks=True):
    for name, parameter in model.backbone.named_parameters():
        parameter.requires_grad_("lora_" in name and not freeze_adapter)
    model.freeze_original_tasks = bool(freeze_original_tasks)
    model.fusion_config["freeze_original_tasks"] = bool(freeze_original_tasks)
    if freeze_original_tasks:
        for module in [model.projector, model.fibrosis_head, model.copd_head]:
            module.requires_grad_(False)
        model.missing_ct_prefix.requires_grad_(False)
    return model


def build_fusion_from_checkpoint(
    source_checkpoint,
    train_records,
    device="cpu",
    freeze_adapter=False,
    freeze_original_tasks=True,
    **fusion_cfg,
):
    source = load_shared_model(source_checkpoint, device=device)
    architecture = {
        k: source.architecture_config[k]
        for k in [
            "feature_dim",
            "prefix_tokens",
            "projection_hidden",
            "head_hidden",
            "modality_dropout",
            "head_dropout",
            "clinical_prior_mode",
        ]
    }
    model = ClinicalFusionLLM(
        source.backbone,
        fit_numeric_state(train_records),
        clinical_prior_config=source.clinical_prior_config,
        **architecture,
        **fusion_cfg,
    )
    result = model.load_state_dict(source.state_dict(), strict=False)
    expected = ("numeric_", "query_fibrosis_", "query_copd_")
    if result.unexpected_keys or any(
        not key.startswith(expected) for key in result.missing_keys
    ):
        raise ValueError(
            "Warm-start fusion weights failed to match the source checkpoint"
        )
    return configure_fusion_training(
        model.to(device), freeze_adapter, freeze_original_tasks
    )


def prepare_fusion_record(record, tokenizer, max_tokens=256, root=None, model=None):
    if model is None:
        raise ValueError("Fitted numeric preprocessing is required")
    return {
        **prepare_record_inputs(
            record, tokenizer, max_tokens, root, model.clinical_prior_config
        ),
        "numeric_features": numeric_vector(record, model.numeric_state),
    }


def collate_fusion_inputs(examples, pad_id):
    return {
        **collate_inputs(examples, pad_id),
        "numeric_features": torch.from_numpy(
            np.stack([e["numeric_features"] for e in examples])
        ),
    }


@torch.no_grad()
def predict_fusion_records(
    model,
    tokenizer,
    records,
    batch_size=8,
    max_tokens=256,
    device=None,
    force_missing_ct=False,
    root=None,
):
    model.eval()
    device = torch.device(device or next(model.parameters()).device)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    predictions = []
    for start in range(0, len(records), batch_size):
        selected = records[start : start + batch_size]
        batch = {
            k: v.to(device)
            for k, v in collate_fusion_inputs(
                [
                    prepare_fusion_record(r, tokenizer, max_tokens, root, model)
                    for r in selected
                ],
                pad,
            ).items()
        }
        if force_missing_ct:
            batch["ct_present"].zero_()
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            result = model(**batch)
        for i, record in enumerate(selected):
            row = {
                "patient_id": record["patient_id"],
                "task": record["task"],
                "ct_present_used": bool(batch["ct_present"][i]),
                "clinical_prior_mode": model.clinical_prior_mode,
            }
            if record["task"] == "fibrosis":
                row.update(
                    fibrosis_slope_1000ml=float(result["fibrosis_slope_1000ml"][i]),
                    fibrosis_prior_1000ml=float(batch["fibrosis_prior"][i]),
                    fibrosis_residual_1000ml=float(
                        result["fibrosis_residual_1000ml"][i]
                    ),
                    fibrosis_numeric_query_correction=float(
                        result["fibrosis_numeric_query_correction"][i]
                    ),
                )
            else:
                row.update(
                    copd_logit=float(result["copd_logit"][i]),
                    copd_probability=float(torch.sigmoid(result["copd_logit"][i])),
                    copd_prior_logit=float(batch["copd_prior"][i]),
                    copd_residual_logit=float(result["copd_residual_logit"][i]),
                    copd_numeric_query_correction=float(
                        result["copd_numeric_query_correction"][i]
                    ),
                )
            predictions.append(row)
    return predictions


def save_fusion_model(model, directory, base_model, lora_config=None):
    save_shared_model(model, directory, base_model, lora_config)
    directory = Path(directory)
    numeric_path = directory / "clinical_numeric_state.json"
    numeric_path.write_text(
        json.dumps(model.numeric_state, indent=2, allow_nan=False) + "\n"
    )
    config_path = directory / "model_config.json"
    config = json.loads(config_path.read_text())
    config.update(
        model_type="clinical_fusion_v1",
        fusion=model.fusion_config,
        numeric_state_file=numeric_path.name,
        numeric_state_sha256=hashlib.sha256(numeric_path.read_bytes()).hexdigest(),
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n")


def load_fusion_model(directory, device="cpu", dtype=torch.bfloat16):
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModel

    directory = Path(directory)
    config = json.loads((directory / "model_config.json").read_text())
    numeric_path = directory / config["numeric_state_file"]
    prior_path = (
        directory / config["clinical_prior_file"]
        if config.get("clinical_prior_file")
        else None
    )
    files_to_verify = [(numeric_path, config["numeric_state_sha256"])]
    if prior_path is not None:
        files_to_verify.append((prior_path, config["clinical_prior_sha256"]))
    for path, expected in files_to_verify:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Numeric preprocessing or prior checksum mismatch")
    backbone = AutoModel.from_pretrained(
        config["base_model"],
        local_files_only=True,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    backbone.requires_grad_(False)
    backbone = PeftModel.from_pretrained(
        backbone, directory / "adapter", is_trainable=False
    )
    architecture = {
        k: config["architecture"][k]
        for k in [
            "feature_dim",
            "prefix_tokens",
            "projection_hidden",
            "head_hidden",
            "modality_dropout",
            "head_dropout",
            "clinical_prior_mode",
        ]
    }
    model = ClinicalFusionLLM(
        backbone,
        json.loads(numeric_path.read_text()),
        clinical_prior_config=json.loads(prior_path.read_text())
        if prior_path is not None
        else None,
        **architecture,
        **config["fusion"],
    )
    result = model.load_state_dict(
        load_file(str(directory / "task_modules.safetensors")), strict=False
    )
    if result.unexpected_keys or any(
        not k.startswith("backbone.") for k in result.missing_keys
    ):
        raise ValueError("Numeric-fusion checkpoint module mismatch")
    return model.to(device).eval()
