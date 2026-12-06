"""Original frozen Qwen embeddings of allowlisted baseline clinical text."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lungct.flexible_trajectory_v2 import safe_record


class FrozenClinicalTextEncoder:
    def __init__(self, model, tokenizer, device):
        self.device = torch.device(device)
        self.model = model.to(self.device).requires_grad_(False).eval()
        self.tokenizer = tokenizer
        if any("lora" in name.lower() for name, _ in model.named_parameters()):
            raise ValueError(
                "The clinical-text foundation bank excludes supervised adapters"
            )

    @classmethod
    def from_manifest(cls, manifest_path, root, device="cuda:0"):
        from transformers import AutoModel, AutoTokenizer

        root = Path(root)
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("model") != "Qwen/Qwen3-1.7B"
            or manifest.get("supervised_OSIC_adapters_or_heads_loaded") is not False
            or manifest.get("trainable_parameters") != 0
        ):
            raise ValueError("Expected an original, frozen Qwen foundation-text bank")
        registry = json.loads(
            (root / "metadata/qwen_base_clinical_runtime.json").read_text()
        )
        if (
            registry.get("model") != manifest["model"]
            or registry.get("revision") != manifest["revision"]
            or registry.get("source_feature_manifest_sha256")
            != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Original Qwen runtime assets do not match the feature bank"
            )
        expected_assets = dict(registry["asset_sha256"])
        required = {
            f"models/pretrained/qwen3_1_7b/{name}"
            for name in ["config.json", "tokenizer.json", "tokenizer_config.json"]
        }
        if not required.issubset(expected_assets):
            raise ValueError("Original Qwen config and tokenizer assets must be pinned")
        for relative, expected in manifest["source_model_files"].items():
            if relative in expected_assets and expected_assets[relative] != expected:
                raise ValueError("Conflicting original Qwen asset identities")
            expected_assets[relative] = expected
        for relative, expected in expected_assets.items():
            with (root / relative).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError("Original Qwen checkpoint changed")
        intake = root / "src/lungct/flexible_trajectory_v2.py"
        if (
            hashlib.sha256(intake.read_bytes()).hexdigest()
            != manifest["baseline_intake_sha256"]
        ):
            raise ValueError("Baseline text intake changed")
        directory = root / "models/pretrained/qwen3_1_7b"
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModel.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        return cls(model, tokenizer, device)

    @torch.no_grad()
    def encode(self, records):
        if not records:
            return np.empty((0, 4096), dtype=np.float32)
        safe = [safe_record({**r, "features_path": None}) for r in records]
        tokenizer = self.tokenizer
        pad = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        vectors = []
        for start in range(0, len(safe), 8):
            selected = safe[start : start + 8]
            count = len(selected)
            selected = selected + [selected[-1]] * (8 - count)
            ids = torch.full((8, 256), pad, dtype=torch.long, device=self.device)
            mask = torch.zeros_like(ids)
            for i, row in enumerate(selected):
                tokens = tokenizer(
                    row["prompt"], add_special_tokens=True, truncation=False
                )["input_ids"]
                if not 0 < len(tokens) < 256:
                    raise ValueError(
                        "Baseline prompt lies outside the fixed text budget"
                    )
                ids[i, : len(tokens)] = torch.tensor(tokens, device=self.device)
                mask[i, : len(tokens)] = 1
            positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
            hidden = self.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                use_cache=False,
            ).last_hidden_state.float()
            mean = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            last = hidden[torch.arange(8, device=self.device), mask.sum(1) - 1]
            values = torch.cat([mean, last], -1).cpu().numpy()[:count]
            if values.shape != (count, 4096) or not np.isfinite(values).all():
                raise ValueError("Invalid frozen clinical-text features")
            vectors.append(values)
        return np.concatenate(vectors)
