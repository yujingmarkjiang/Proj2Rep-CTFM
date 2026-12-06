'Shared pretrained language transformer with separate FVC and COPD heads.'

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


class SharedLungLLM(nn.Module):
    'LoRA-configured transformer plus learned missing-modality prefix/heads.'

    def __init__(
        self,
        backbone,
        feature_dim=2560,
        prefix_tokens=9,
        projection_hidden=128,
        head_hidden=128,
        modality_dropout=0.2,
        head_dropout=0.1,
        clinical_prior_mode="none",
        clinical_prior_config=None,
    ):
        super().__init__()
        if not 0 <= modality_dropout <= 1:
            raise ValueError("Modality dropout must lie in [0,1]")
        if min(feature_dim, prefix_tokens, projection_hidden, head_hidden) < 1:
            raise ValueError("Prefix and hidden dimensions must be positive")
        self.backbone = backbone
        for name, parameter in backbone.named_parameters():
            if parameter.requires_grad and "lora_" not in name:
                raise ValueError(f"Only LoRA backbone parameters may train: {name}")
        self.feature_dim, self.prefix_tokens = int(feature_dim), int(prefix_tokens)
        self.hidden_size = int(backbone.get_input_embeddings().weight.shape[1])
        self.modality_dropout = float(modality_dropout)
        if clinical_prior_mode not in ("none", "fixed_baseline_residual"):
            raise ValueError("Unsupported clinical-prior mode")
        if clinical_prior_mode != "none" and clinical_prior_config is None:
            raise ValueError("Residual mode requires fixed fitted clinical priors")
        self.clinical_prior_mode = clinical_prior_mode
        self.clinical_prior_config = clinical_prior_config
        self.projector = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, projection_hidden),
            nn.GELU(),
            nn.Linear(projection_hidden, self.hidden_size),
        )
        self.missing_ct_prefix = nn.Parameter(
            torch.randn(prefix_tokens, self.hidden_size) * 0.02
        )

        def head():
            return nn.Sequential(
                nn.LayerNorm(self.hidden_size),
                nn.Linear(self.hidden_size, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, 1),
            )

        self.fibrosis_head, self.copd_head = head(), head()
        nn.init.zeros_(self.fibrosis_head[-1].weight)
        nn.init.zeros_(self.fibrosis_head[-1].bias)
        nn.init.normal_(self.copd_head[-1].weight, std=0.001)
        nn.init.zeros_(self.copd_head[-1].bias)
        if clinical_prior_mode != "none":
            nn.init.zeros_(self.copd_head[-1].weight)
        self.architecture_config = {
            "feature_dim": feature_dim,
            "prefix_tokens": prefix_tokens,
            "projection_hidden": projection_hidden,
            "head_hidden": head_hidden,
            "modality_dropout": modality_dropout,
            "head_dropout": head_dropout,
            "clinical_prior_mode": clinical_prior_mode,
            "fibrosis_output": "annual_slope_1000ml",
            "copd_output": "binary_logit",
        }

    def prepare_inputs(self, input_ids, attention_mask, ct_features, ct_present):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("Input IDs must have shape [batch,tokens] and int64 dtype")
        if attention_mask.shape != input_ids.shape or not torch.all(
            (attention_mask == 0) | (attention_mask == 1)
        ):
            raise ValueError("A binary attention mask matching tokens is required")
        if not attention_mask.bool().any(1).all():
            raise ValueError("Every patient needs a visible text token")
        expected = (len(input_ids), self.prefix_tokens, self.feature_dim)
        if ct_features.shape != expected or ct_present.shape != (len(input_ids),):
            raise ValueError(
                f"Expected CT features {expected} and per-patient presence mask"
            )
        if not ct_features.is_floating_point() or not torch.isfinite(ct_features).all():
            raise ValueError("CT features must be finite floating-point tokens")
        if ct_present.dtype != torch.bool:
            raise ValueError("CT presence must be boolean")
        parameter = next(self.projector.parameters())
        features = ct_features.detach().to(parameter)
        projected = self.projector(features)
        present = ct_present.to(projected.device)
        if self.training and self.modality_dropout:
            present = present & (
                torch.rand(len(present), device=present.device) >= self.modality_dropout
            )
        prefix = torch.where(
            present[:, None, None],
            projected,
            self.missing_ct_prefix[None].to(projected),
        )
        embedding = self.backbone.get_input_embeddings()
        text = embedding(input_ids.to(embedding.weight.device))
        prefix = prefix.to(text)
        mask = torch.cat(
            (
                torch.ones(
                    len(text), self.prefix_tokens, device=text.device, dtype=torch.long
                ),
                attention_mask.to(device=text.device, dtype=torch.long),
            ),
            dim=1,
        )
        positions = mask.cumsum(-1) - 1
        positions.masked_fill_(mask == 0, 0)
        return {
            "inputs_embeds": torch.cat((prefix, text), dim=1),
            "attention_mask": mask,
            "position_ids": positions,
        }

    def forward(
        self,
        input_ids,
        attention_mask,
        ct_features,
        ct_present,
        fibrosis_prior=None,
        copd_prior=None,
    ):
        inputs = self.prepare_inputs(input_ids, attention_mask, ct_features, ct_present)
        result = self.backbone(**inputs, use_cache=False, return_dict=True)
        hidden = result.last_hidden_state
        
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None].expand(
            len(hidden), -1
        )
        last = positions.masked_fill(~inputs["attention_mask"].bool(), -1).max(1).values
        pooled = hidden[torch.arange(len(hidden), device=hidden.device), last]
        head_dtype = next(self.fibrosis_head.parameters()).dtype
        pooled = pooled.to(head_dtype)
        fvc_residual = self.fibrosis_head(pooled).squeeze(-1).float()
        copd_residual = self.copd_head(pooled).squeeze(-1).float()
        if self.clinical_prior_mode != "none":
            if fibrosis_prior is None or copd_prior is None:
                raise ValueError(
                    "Clinical residual inference requires both prior tensors"
                )
            if (
                fibrosis_prior.shape != fvc_residual.shape
                or copd_prior.shape != copd_residual.shape
            ):
                raise ValueError("Clinical prior tensors must match the patient batch")
            if (
                not torch.isfinite(fibrosis_prior).all()
                or not torch.isfinite(copd_prior).all()
            ):
                raise ValueError("Clinical prior outputs must be finite")
            fvc = fvc_residual + fibrosis_prior.to(fvc_residual)
            copd = copd_residual + copd_prior.to(copd_residual)
        else:
            fvc, copd = fvc_residual, copd_residual
        return {
            "fibrosis_slope_1000ml": fvc,
            "copd_logit": copd,
            "fibrosis_residual_1000ml": fvc_residual,
            "copd_residual_logit": copd_residual,
        }


def multitask_loss(
    outputs,
    task_ids,
    baseline_fvc_ml,
    elapsed_years,
    target_fvc_ml,
    target_mask,
    copd_labels,
    fvc_scale_ml=1000.0,
    copd_loss_scale=1.0,
):
    'Equal-task loss; FVC first averages visits within each patient.'
    if fvc_scale_ml <= 0 or copd_loss_scale <= 0:
        raise ValueError("Task loss scales must be positive")
    fibrosis, copd = task_ids == 0, task_ids == 1
    if not torch.all(fibrosis | copd):
        raise ValueError("Task IDs must be zero (fibrosis) or one (COPD)")
    forecast = (
        baseline_fvc_ml[:, None]
        + outputs["fibrosis_slope_1000ml"][:, None] * 1000 * elapsed_years
    )
    per_patient = (
        ((forecast - target_fvc_ml) / fvc_scale_ml).square() * target_mask
    ).sum(1) / target_mask.sum(1).clamp(min=1)
    fvc_loss = (per_patient * fibrosis).sum() / fibrosis.sum().clamp(min=1)
    bce = nn.functional.binary_cross_entropy_with_logits(
        outputs["copd_logit"], copd_labels, reduction="none"
    )
    copd_loss = (bce * copd).sum() / copd.sum().clamp(min=1)
    return {
        "loss": 0.5 * (fvc_loss + copd_loss / copd_loss_scale),
        "fibrosis_mse": fvc_loss,
        "copd_bce": copd_loss,
        "patient_fvc_mse": per_patient,
        "patient_copd_bce": bce,
    }


def build_shared_model(
    base_model,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    dtype=torch.bfloat16,
    **architecture,
):
    """Load local pinned Qwen transformer and attach the only trainable weights."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        base_model,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    backbone.requires_grad_(False)
    backbone.config.use_cache = False
    backbone = get_peft_model(
        backbone,
        LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        ),
    )
    return SharedLungLLM(backbone, **architecture)


def save_shared_model(model, directory, base_model, lora_config=None):
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(directory / "adapter", safe_serialization=True)
    task_state = {
        name: tensor.detach().contiguous().cpu()
        for name, tensor in model.state_dict().items()
        if not name.startswith("backbone.")
    }
    save_file(task_state, str(directory / "task_modules.safetensors"))
    config = {
        "base_model": str(base_model),
        "architecture": model.architecture_config,
        "lora": lora_config or {},
        "clinical_validation": False,
    }
    if model.clinical_prior_config is not None:
        import hashlib

        prior_path = directory / "clinical_priors.json"
        prior_path.write_text(
            json.dumps(model.clinical_prior_config, indent=2, allow_nan=False) + "\n"
        )
        config.update(
            clinical_prior_file=prior_path.name,
            clinical_prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),
        )
    (directory / "model_config.json").write_text(json.dumps(config, indent=2) + "\n")


def load_shared_model(directory, device="cpu", dtype=torch.bfloat16):
    """Load the fitted two-head wrapper; feature inputs retain native 9x2560."""
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModel

    directory = Path(directory)
    config = json.loads((directory / "model_config.json").read_text())
    backbone = AutoModel.from_pretrained(
        config["base_model"],
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    backbone.requires_grad_(False)
    backbone = PeftModel.from_pretrained(
        backbone, directory / "adapter", is_trainable=False
    )
    
    constructor_keys = {
        "feature_dim",
        "prefix_tokens",
        "projection_hidden",
        "head_hidden",
        "modality_dropout",
        "head_dropout",
        "clinical_prior_mode",
    }
    architecture = {
        key: value
        for key, value in config["architecture"].items()
        if key in constructor_keys
    }
    if config.get("clinical_prior_file"):
        import hashlib

        prior_path = directory / config["clinical_prior_file"]
        if (
            hashlib.sha256(prior_path.read_bytes()).hexdigest()
            != config["clinical_prior_sha256"]
        ):
            raise ValueError("Fixed clinical-prior checkpoint checksum mismatch")
        architecture["clinical_prior_config"] = json.loads(prior_path.read_text())
    model = SharedLungLLM(backbone, **architecture)
    loaded = load_file(str(directory / "task_modules.safetensors"))
    result = model.load_state_dict(loaded, strict=False)
    if result.unexpected_keys or any(
        not key.startswith("backbone.") for key in result.missing_keys
    ):
        raise ValueError("Task-module checkpoint keys do not match the architecture")
    return model.to(device).eval()


def export_clinical_priors(fvc_model, copd_model):
    """Export fitted baseline numbers into a self-contained, auditable artifact."""
    import hashlib

    import joblib
    import numpy as np

    fvc_path, copd_path = Path(fvc_model), Path(copd_model)
    values = np.load(fvc_path, allow_pickle=False)
    pipeline = joblib.load(copd_path)
    preprocess = pipeline.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["numeric"]
    imputer, scaler = numeric.named_steps["impute"], numeric.named_steps["scale"]
    numeric_columns = next(
        columns for name, _, columns in preprocess.transformers_ if name == "numeric"
    )
    model = pipeline.named_steps["model"]
    return {
        "format_version": 1,
        "mode": "fixed_baseline_residual",
        "fibrosis": {
            "mean": values["clinical_mean"].tolist(),
            "scale": values["clinical_scale"].tolist(),
            "coefficients": values["coefficients"].tolist(),
        },
        "copd": {
            "numeric_columns": list(numeric_columns),
            "impute_median": imputer.statistics_.tolist(),
            "missing_indicator_columns": imputer.indicator_.features_.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "smoking_categories": preprocess.named_transformers_["smoking"]
            .categories_[0]
            .tolist(),
            "coefficients": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
        },
        "provenance": {
            "fibrosis_source": str(fvc_path),
            "fibrosis_sha256": hashlib.sha256(fvc_path.read_bytes()).hexdigest(),
            "copd_source": str(copd_path),
            "copd_sha256": hashlib.sha256(copd_path.read_bytes()).hexdigest(),
            "baseline_parameters_fit_on_training_only": True,
            "baseline_hyperparameters_validation_selected": True,
            "inference_dependency": "All fitted numbers embedded; original source files not required",
        },
    }


def fixed_clinical_prior_outputs(record, config):
    """Use only baseline/pre-BD numerical fields, never follow-up or labels."""
    import numpy as np

    if config is None:
        return {"fibrosis_prior": 0.0, "copd_prior": 0.0}
    if record["task"] == "fibrosis":
        from lungct.advanced_longitudinal import clinical_features

        state = config["fibrosis"]
        x = (clinical_features(record) - state["mean"]) / state["scale"]
        slope = float(np.r_[x, 1] @ np.asarray(state["coefficients"]))
        return {"fibrosis_prior": slope, "copd_prior": 0.0}
    if record["task"] != "copd":
        raise ValueError("Clinical priors require a recognized research task")
    state = config["copd"]
    features = record["features"]
    raw = np.asarray(
        [features.get(name, np.nan) for name in state["numeric_columns"]], float
    )
    missing = np.isnan(raw)
    filled = np.where(missing, state["impute_median"], raw)
    indicators = missing[np.asarray(state["missing_indicator_columns"], int)].astype(
        float
    )
    numeric = (np.r_[filled, indicators] - state["mean"]) / state["scale"]
    smoking = np.asarray(
        [
            float(features.get("smoking_status") == c)
            for c in state["smoking_categories"]
        ]
    )
    logit = float(
        np.r_[numeric, smoking] @ np.asarray(state["coefficients"]) + state["intercept"]
    )
    if not np.isfinite(logit):
        raise ValueError("COPD numerical prior produced a nonfinite logit")
    return {"fibrosis_prior": 0.0, "copd_prior": logit}


def prepare_record_inputs(
    record, tokenizer, max_tokens=256, root=None, clinical_prior_config=None
):
    """Encode only prompt and optional frozen CT; never access target fields."""
    import hashlib

    import numpy as np

    encoded = tokenizer(
        record["prompt"],
        add_special_tokens=True,
        max_length=max_tokens,
        truncation=True,
    )
    if not encoded["input_ids"]:
        raise ValueError("Prompts must contain tokens")
    feature_path = record.get("features_path")
    features = np.zeros((9, 2560), dtype=np.float32)
    if feature_path:
        path = Path(feature_path)
        if not path.is_absolute():
            path = Path(root or Path.cwd()) / path
        if record.get("features_sha256"):
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != record["features_sha256"]:
                raise ValueError(
                    f"CT feature checksum mismatch: {record['patient_id']}"
                )
        features = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if features.size != 9 * 2560 or not np.isfinite(features).all():
            raise ValueError("Expected nine finite native 2560-dimensional CT tokens")
        features = features.reshape(9, 2560)
    return {
        "input_ids": encoded["input_ids"],
        "ct_features": features,
        "ct_present": bool(feature_path),
        **fixed_clinical_prior_outputs(record, clinical_prior_config),
    }


def collate_inputs(examples, pad_token_id):
    import numpy as np

    length = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), length), int(pad_token_id), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, example in enumerate(examples):
        n = len(example["input_ids"])
        ids[i, :n] = torch.tensor(example["input_ids"], dtype=torch.long)
        mask[i, :n] = 1
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "ct_features": torch.from_numpy(np.stack([e["ct_features"] for e in examples])),
        "ct_present": torch.tensor(
            [e["ct_present"] for e in examples], dtype=torch.bool
        ),
        "fibrosis_prior": torch.tensor(
            [e.get("fibrosis_prior", 0.0) for e in examples], dtype=torch.float32
        ),
        "copd_prior": torch.tensor(
            [e.get("copd_prior", 0.0) for e in examples], dtype=torch.float32
        ),
    }


@torch.no_grad()
def predict_records(
    model,
    tokenizer,
    records,
    batch_size=8,
    max_tokens=256,
    device=None,
    force_missing_ct=False,
    root=None,
):
    """Target-free batched inference; explicit CT-missing ablation supported."""
    model.eval()
    device = torch.device(device or next(model.parameters()).device)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    output = []
    for begin in range(0, len(records), batch_size):
        selected = records[begin : begin + batch_size]
        encoded = [
            prepare_record_inputs(
                r, tokenizer, max_tokens, root, model.clinical_prior_config
            )
            for r in selected
        ]
        batch = {
            name: value.to(device)
            for name, value in collate_inputs(encoded, pad).items()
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
                )
            else:
                row.update(
                    copd_logit=float(result["copd_logit"][i]),
                    copd_probability=float(torch.sigmoid(result["copd_logit"][i])),
                    copd_prior_logit=float(batch["copd_prior"][i]),
                    copd_residual_logit=float(result["copd_residual_logit"][i]),
                )
            output.append(row)
    return output
