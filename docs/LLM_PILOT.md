# Public report-presence LoRA pilot

This completed experiment adapts Qwen3-1.7B to **binary presence questions over supplied lung-region report text**. No CT pixels, early-disease labels, treatment outcomes or clinical records were used. Its results measure agreement with public source presence annotations, not medical diagnostic accuracy, clinical utility or treatment benefit.

## Actual run

- Base model: official `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; local-only native Transformers loading, no remote custom code.
- Public supervision: `RadGenome/RadGenome-ChestCT`, revision `9f7043ea46a5bfa1adc5f209be017fd085527b28`. The original `Presence` answer and provider question template were used with report context, filtered for lung anatomy and explicit literal/negation evidence by the dataset builder.
- Labels are primarily automated/weak. The provider's manual-verification claim for its official validation partition has not been independently audited here. Literal/negation filtering is heuristic and can miss scope ambiguity.
- Eligible splits: 2,000 training, 128 validation, 128 test patients; one example per patient, each split balanced 50/50 Yes/No. Patient IDs and normalized report contexts are disjoint between splits. Official training supplies training; the provider's official validation is divided into validation/test by deterministic patient-ID hashing.
- The fixed 100 optimizer updates consumed **1,600 distinct training patients**, rather than all 2,000 eligible patients. The run stopped after 200 local microbatches in epoch zero; exact seen-patient IDs are reconstructed from saved sampler state in `results/llm_pilot/training_seen_patient_ids.json`.
- Four actual DDP ranks used physical GPUs 4–7. LoRA rank 8, alpha 16, dropout 0.05, query/value projection targets: 1,605,632 trainable parameters within a 1,722,180,608-parameter base-plus-adapter model.
- BF16, native SDPA, answer-only causal language-model loss; microbatch 2, gradient accumulation 2, global batch 16; learning rate 1e-4 with 10-update warmup and cosine decay; seed 20261114; maximum sequence 768, context budget 512 tokens. No selected input was truncated.
- Training phase: **59.23 seconds**, excluding model loading, initial baseline evaluation and final held-out evaluation. This is about 0.066 GPU-hours across the four ranks for the training phase.
- Validation was evaluated only at prespecified updates 25/50/75/100. The adapter with minimum validation answer-token NLL was selected; update 100 won (validation NLL 0.007038 versus baseline 0.508934).
- The selected checkpoint was frozen before the paired baseline/adapted held-out test and question-only ablation. Test results did not select checkpoints or trigger retraining.

## Held-out results

All four conditions generated strict valid Yes/No answers for all 128 test examples. Token F1 equals normalized exact match here because targets are binary.

| Frozen condition | Correct / 128 | Weak-reference binary accuracy | Answer-token NLL |
|---|---:|---:|---:|
| Base model + report context | 103 / 128 | 80.47% | 0.452899 |
| Selected LoRA + report context | 126 / 128 | 98.44% | 0.012858 |
| Base model, question only | 63 / 128 | 49.22% | 2.135768 |
| Selected LoRA, question only | 56 / 128 | 43.75% | 0.401980 |

The adapted model's Wilson 95% interval for this 126/128 agreement is 94.48–99.57%. The below-chance-to-chance question-only scores support report-context dependence in this constructed task, but do not prove causal grounding, robustness to adversarial reports or absence of other dataset shortcuts. This balanced convenience sample does not represent clinical prevalence.

Exact metrics: `results/llm_pilot/metrics.json`. Per-patient generated answers for every condition: `results/llm_pilot/*_predictions.jsonl`. Confidence intervals and exact counts: `results/llm_pilot/artifact_verification.json`.

## Reproduction

```bash
.venv/bin/python scripts/llm_pilot.py --self-test
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONUNBUFFERED=1 .venv/bin/torchrun \
  --standalone --nnodes=1 --nproc_per_node=4 scripts/llm_pilot.py \
  --config configs/llm_pilot.json
```

The self-test checks that report/instruction/question tokens are masked from training loss, answer/EOS tokens are supervised, padding is masked, and deliberate patient/context overlap is rejected. The real dataset is also checked for patient/context leakage before training. The entry point enforces physical GPU visibility `4,5,6,7` for this locked four-rank pilot.

## Local inference

```bash
CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/llm_infer.py \
  --report-file results/llm_pilot/demo_report.txt \
  --question 'Does the report describe emphysematous changes?' \
  --adapter checkpoints/llm_pilot/best_adapter
```

This command was actually run on the public held-out report for patient `valid_419`, containing minimal emphysematous changes. It returned:

```json
{
  "raw_answer": "Yes.",
  "valid_binary": true,
  "binary_answer": "yes",
  "context_truncated": false
}
```

The full actual output is in `results/llm_pilot/demo_output.json`; the original source question/answer and source-row provenance are retained in `demo_input.json`. The demonstration uses a semantically equivalent report-presence question; it is separate from the already frozen test metrics.

The CLI uses the local base checkpoint and adapter, `trust_remote_code=False`, thinking disabled, deterministic decoding and at most eight new tokens. It reports raw answer and strict binary validity; it does not invent a confidence estimate. It rejects silent report truncation and treatment/management-advice questions. A test question asking whether to start antifibrotic treatment was rejected before model loading with exit code 2; the recorded error is `results/llm_pilot/rejected_treatment_stderr.txt`.

## Saved state and integrity

- Selected adapter: `checkpoints/llm_pilot/best_adapter/adapter_model.safetensors`.
- SHA-256: `4fd52e493c6cd3b15423405bcfc1a185a62e9b46d562210f2698da47ae71b6e1`.
- Last adapter: `checkpoints/llm_pilot/last_adapter/`.
- Optimizer/scheduler/update/epoch/next-batch state: `checkpoints/llm_pilot/training_state.pt`.
- Four rank-specific Python/NumPy/CPU/CUDA RNG states: `checkpoints/llm_pilot/rng_rank*.pt`.
- All 112 saved adapter tensors were finite. All 56 LoRA B matrices are nonzero, providing direct evidence of parameter updates from PEFT's default zero-B initialization.
- Training-state and RNG files load through restricted `torch.load(..., weights_only=True)`.
- Historical training-rank weight checksums were not recorded. Four-rank DDP gradient synchronization was used; loading the same adapter later is not presented as an independent audit of historical rank equality.
- A separate actual Qwen LoRA training hardware check subsequently passed across all eight B200 GPUs: gradients were finite and parameters matched rank zero. Its report is `results/environment/qwen_8gpu_training.json`. Those ephemeral steps did not modify this pilot's selected adapter or its held-out evaluation and are not represented as historical per-rank checksums for this four-rank run.
- Exact data/config/code/checkpoint hashes are in `results/llm_pilot/artifact_verification.json`; data provenance and split hashes are in `metadata/dataset_llm_pilot.json` and `results/llm_pilot/data_audit.json`.

## Limits and next validation

This is a completed adaptation and inference experiment, not the proposed publication's clinical result. Its simple known-template targets and selected literal evidence make it easier than open-ended report understanding. Model inputs already contain a report describing the findings, so this experiment does not test CT interpretation, early diagnosis, disease progression, individualized treatment benefit, or a lung digital twin.

Next evaluate harder negation, uncertainty and contradiction cases with expert adjudication; include independent local reports and clinically representative prevalence; then validate any image-conditioning interface and the intended clinical decision separately. Treatment decisions require appropriate pretreatment outcomes/comparators and clinical study design, not this language adapter.

The Qwen base release is Apache-2.0. RadGenome's public license tag and README impose differing reuse descriptions, including additional academic/research-only and no-redistribution conditions. Preserve source terms and resolve release permissions before redistributing data or derived assets beyond this local research work.
