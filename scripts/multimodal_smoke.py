#!/usr/bin/env python3
'Exercise a frozen CT-feature/Qwen bridge on a tiny training-only sample.'

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.multimodal import ImagePrefixCausalLM

SYSTEM = (
    "Answer the binary question using the supplied chest CT image representation. "
    "Answer only Yes or No, without explanation. This is a research engineering task."
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def state_digest(module):
    """Hash every parameter/buffer byte, including nonpersistent buffers."""
    digest = hashlib.sha256()
    counts = {}
    collections = (
        ("parameter", module.named_parameters(remove_duplicate=False)),
        ("buffer", module.named_buffers(remove_duplicate=False)),
    )
    for kind, values in collections:
        counts[kind] = 0
        for name, value in values:
            digest.update((kind + ":" + name).encode())
            digest.update(str(value.dtype).encode())
            digest.update(json.dumps(list(value.shape)).encode())
            raw = (
                value.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy()
            )
            digest.update(memoryview(raw))
            counts[kind] += 1
    return {"sha256": digest.hexdigest(), "named_tensor_entries": counts}


def load_records(path):
    document = json.loads(Path(path).read_text())
    records = document.get("records", document.get("selected_records", []))
    if not 2 <= len(records) <= 16:
        raise ValueError("Engineering smoke requires 2 to 16 training examples")
    arrays, audits = [], []
    seen_patients = set()
    for record in records:
        patient = str(record["patient_id"])
        if patient in seen_patients:
            raise ValueError("Smoke examples must have distinct patients")
        seen_patients.add(patient)
        if not str(record["source_volume"]).startswith("train_"):
            raise ValueError("Only training-source images may enter this smoke run")
        answer = str(record["answer"]).strip()
        if answer.lower().rstrip(".") not in {"yes", "no"}:
            raise ValueError("Expected a source binary presence answer")
        if not str(record["question"]).strip():
            raise ValueError("Missing source question")
        feature_path = Path(record["features_path"])
        if not feature_path.is_absolute():
            feature_path = ROOT / feature_path
        feature_path = feature_path.resolve()
        if not feature_path.is_relative_to(ROOT):
            raise ValueError("Feature path escapes project root")
        digest = sha256(feature_path)
        expected = record.get("features_sha256")
        if expected is not None and digest != expected:
            raise ValueError("Recorded feature hash mismatch")
        values = np.load(feature_path, allow_pickle=False)
        if values.shape == (1, 512):
            values = values[0]
        if values.shape != (512,) or not np.isfinite(values).all():
            raise ValueError("Expected one finite 512-dimensional CT feature")
        arrays.append(values.astype(np.float32))
        audits.append(
            {
                "patient_id": patient,
                "source_volume": record["source_volume"],
                "features_path": str(feature_path.relative_to(ROOT)),
                "features_sha256": digest,
            }
        )
    return records, torch.from_numpy(np.stack(arrays)), audits


def encode_record(record, tokenizer):
    
    
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": str(record["question"]).strip()},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(str(record["answer"]).strip(), add_special_tokens=False)[
        "input_ids"
    ]
    answer_ids += [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > 384:
        raise ValueError(
            "Question/answer exceeds smoke token budget; no truncation permitted"
        )
    return {
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


def collate(examples, pad_token_id, prompts_only=False):
    key = "prompt_ids" if prompts_only else "input_ids"
    width = max(len(row[key]) for row in examples)
    tokens, masks, labels = [], [], []
    for row in examples:
        missing = width - len(row[key])
        if prompts_only:
            tokens.append([pad_token_id] * missing + row[key])
            masks.append([0] * missing + [1] * len(row[key]))
        else:
            tokens.append(row[key] + [pad_token_id] * missing)
            masks.append([1] * len(row[key]) + [0] * missing)
            labels.append(row["labels"] + [-100] * missing)
    result = {"input_ids": torch.tensor(tokens), "attention_mask": torch.tensor(masks)}
    if not prompts_only:
        result["labels"] = torch.tensor(labels)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-model", type=Path, default=ROOT / "models/pretrained/qwen3_1_7b"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        parser.error("Positive steps and learning rate required")
    if args.output_dir.exists():
        parser.error("Use a new output directory; existing artifacts are preserved")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    records, features, feature_audit = load_records(args.manifest)
    immutable_features = features.clone()
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer requires an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = [encode_record(record, tokenizer) for record in records]
    batch = {
        k: v.to(device) for k, v in collate(examples, tokenizer.pad_token_id).items()
    }
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
    model = ImagePrefixCausalLM(base).to(device)
    features = features.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if {id(p) for p in trainable} != {id(p) for p in model.projector.parameters()}:
        raise ValueError("Only image-projector parameters may train")
    frozen_before = state_digest(model.language_model)
    projector_before = {
        n: p.detach().clone() for n, p in model.projector.named_parameters()
    }
    args.output_dir.mkdir(parents=True)
    prepared = model.prepare_inputs(features, **batch)
    labels = prepared["labels"]
    if not (labels[:, : model.prefix_tokens] == -100).all().item():
        raise ValueError("Image prefix positions were supervised")
    input_audit = []
    for i, (record, example) in enumerate(zip(records, examples, strict=True)):
        boundary = model.prefix_tokens + len(example["prompt_ids"])
        if not (labels[i, :boundary] == -100).all().item():
            raise ValueError("Question/instruction tokens were supervised")
        supervised = labels[i][labels[i] != -100].tolist()
        expected = example["input_ids"][len(example["prompt_ids"]) :]
        if supervised != expected:
            raise ValueError("Answer-only supervision differs from the source answer")
        input_audit.append(
            {
                "patient_id": record["patient_id"],
                "prompt_text": example["prompt"],
                "prompt_token_count": len(example["prompt_ids"]),
                "supervised_token_ids": supervised,
                "supervised_text": tokenizer.decode(
                    supervised, skip_special_tokens=False
                ),
                "image_prefix_loss_masked": True,
                "prompt_loss_masked": True,
                "report_context_in_prompt": False,
                "source_answer_interpolated_into_prompt": False,
            }
        )
    save_json(args.output_dir / "masked_input_audit.json", input_audit)
    del prepared
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0)
    losses = []
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        result = model(features, **batch, use_cache=False)
        if not torch.isfinite(result.loss).item():
            raise ValueError("Nonfinite language-model loss")
        result.loss.backward()
        if not all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in trainable
        ):
            raise ValueError("Missing or nonfinite image-projector gradient")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable, 1.0, error_if_nonfinite=True
        )
        if gradient_norm.item() <= 0:
            raise ValueError("No gradient reached the image projector")
        optimizer.step()
        losses.append(
            {
                "step": step,
                "answer_token_loss": result.loss.item(),
                "gradient_norm": gradient_norm.item(),
                "finite_gradients": True,
            }
        )
        print(json.dumps(losses[-1]), flush=True)
        del result
    changed = sum(
        not torch.equal(projector_before[n], p.detach())
        for n, p in model.projector.named_parameters()
    )
    if changed == 0 or not all(torch.isfinite(p).all().item() for p in trainable):
        raise ValueError("Projector failed update/finite-value audit")
    if any(p.grad is not None for p in model.language_model.parameters()):
        raise ValueError("Unexpected frozen-language-model gradient")
    if not torch.equal(features.cpu(), immutable_features):
        raise ValueError("Input image features changed")
    model.eval()
    prompts = {
        k: v.to(device)
        for k, v in collate(examples, tokenizer.pad_token_id, True).items()
    }
    with torch.inference_mode():
        reference_logits = (
            model(features, **prompts, use_cache=False).logits[:, -1].float()
        )
        swapped_logits = (
            model(features.flip(0), **prompts, use_cache=False).logits[:, -1].float()
        )
        delta = (reference_logits - swapped_logits).abs()
        if not torch.isfinite(delta).all().item():
            raise ValueError("Nonfinite image-swap sensitivity logits")
        generated = model.generate(
            features,
            **prompts,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    answers = tokenizer.batch_decode(generated.cpu(), skip_special_tokens=True)
    frozen_after = state_digest(model.language_model)
    if frozen_before != frozen_after:
        raise ValueError("Frozen language-model parameters or buffers changed")
    save_file(
        {
            k: v.detach().contiguous().cpu()
            for k, v in model.projector.state_dict().items()
        },
        args.output_dir / "image_projector.safetensors",
    )
    config = {
        "seed": args.seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "base_model": str(args.base_model),
        "base_model_config_sha256": sha256(args.base_model / "config.json"),
        "manifest_sha256": sha256(args.manifest),
        "feature_dim": 512,
        "prefix_tokens": model.prefix_tokens,
        "projection_hidden": 256,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "frozen_language_parameters": sum(
            p.numel() for p in model.language_model.parameters()
        ),
        "encoder_feature_updates": False,
        "language_model_updates": False,
        "script_sha256": sha256(__file__),
        "component_sha256": sha256(ROOT / "src/lungct/multimodal.py"),
        "torch": str(torch.__version__),
        "source_report_context_used": False,
    }
    save_json(args.output_dir / "config.json", config)
    report = {
        "status": "passed_engineering_smoke_only",
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "examples": len(records),
        "losses": losses,
        "changed_projector_tensors": changed,
        "frozen_lm_state_before": frozen_before,
        "frozen_lm_state_after": frozen_after,
        "frozen_lm_parameters_and_buffers_unchanged": True,
        "frozen_image_features_unchanged": True,
        "feature_provenance": feature_audit,
        "projector_sha256": sha256(args.output_dir / "image_projector.safetensors"),
        "image_swap_sensitivity": {
            "max_absolute_next_token_logit_change": delta.max().item(),
            "mean_absolute_next_token_logit_change": delta.mean().item(),
            "scope": "Computational image-path sensitivity only; not evidence of semantic grounding or medical accuracy.",
        },
        "generations": [
            {
                "patient_id": record["patient_id"],
                "question": record["question"],
                "training_reference": record["answer"],
                "raw_answer": answer,
            }
            for record, answer in zip(records, answers, strict=True)
        ],
        "clinical_validation": False,
        "holdout_evaluation": False,
        "limitations": [
            "Two-example-style execution check cannot establish accuracy or generalization.",
            "Training targets are weak report-derived labels; no report context is supplied as model input.",
            "Public foundation pretraining overlap is possible.",
            "Image-swap sensitivity does not demonstrate correct visual reasoning.",
        ],
    }
    save_json(args.output_dir / "summary.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "examples": len(records),
                "trainable_parameters": config["trainable_parameters"],
                "frozen_language_model_unchanged": True,
                "output_dir": str(args.output_dir),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
