# Continued pretrained lung-model training

Three additional experiments continued the saved shared model on **all eight B200 GPUs**, adding **448 optimizer updates** across 56 new epochs in total. The numerical-query extension learned additional training signal, but its validation gain was negligible and later epochs overfit. The prior selected checkpoint remains the practical research default under the root selection receipt. This document reports development evidence only.

## Weight continuation and data boundaries

All three fits start from `checkpoints/shared_lung_v1c/best`, the original LoRA experiment's epoch-5 weights. The original run continued through epoch 25, and its saved final optimizer state belongs to the final/last model, not the epoch-5 best model. These runs therefore load the best adapter and task weights, then start a new AdamW optimizer and cosine schedule. They are **weight warm starts with an optimizer restart**, not exact optimizer-state resumes. Each new final optimizer/scheduler state is saved alongside its matching `last` weights for future work; it must not be attached to a different `best` checkpoint.

Training still uses 65 OSIC fibrosis patients and 253 NHANES obstruction adults; selection uses the same 29 fibrosis patients and 233 obstruction adults as before. Both datasets contain one record per patient, with all future fibrosis targets confined to that patient's record. Equal task sampling oversamples the smaller fibrosis cohort, and FVC loss first averages visits within each patient. No calibration, CT-quality stress, temporal-test or original old-test outcomes are opened by these continued trainers or this report. Their earlier results remain historical. Repeated exploration of the same validation cohorts can overfit model selection and cannot establish new clinical generalization.

## What changed in the model

The existing pretrained Qwen3-1.7B language model, frozen NV-Reason CT features, baseline-anchored FVC slope head, obstruction head and fixed clinical priors remain. The new extension supplies exact clinical values to a small trainable numerical path rather than relying entirely on decimal values inside text tokens:

1. An explicit allowlist extracts 15 baseline/pre-bronchodilator values. Post-bronchodilator measurements, future FVC, targets, patient IDs, supplied prior offsets and arbitrary prompt text cannot enter these values.
2. Medians, means and scales are fitted **only on the training patients**, separately for each disease task. Entirely missing task columns receive median 0 and scale 1. Fifteen standardized values, fifteen missingness indicators and two task indicators form a 32-dimensional vector.
3. A small projector turns the vector into one decision-query token appended after the clinical text. The original heads still pool the original last visible text token. Causal attention prevents the appended query from changing earlier text representations.
4. New scalar heads read the numerical query's hidden state. Small numerical skip heads also receive the exact vector. Their final layers start at zero, preserving the saved predictor at initialization rather than replacing it with random new decisions.

The query attends the same pretrained language/CT context. The original task modules are frozen in the two fusion conditions. One condition freezes the transformer and its existing adapters; the other also updates small LoRA adapters. Original frozen-head dropout is disabled, while LoRA dropout and CT-modality dropout can still act as training augmentation. Frozen weights alone do not imply deterministic training features. Evaluation disables dropout.

Implementation: [numeric fusion](../src/lungct/clinical_fusion.py), [continued trainer](../scripts/train_shared_lung_continued.py), [focused fusion tests](../tests/test_clinical_fusion.py). Zero-initialization parity, gradients into the new projector/query/skip paths, padding invariance, missingness, train-only fitting and an actual tiny-Qwen save/reload round trip were tested. Numeric-state checksums reject tampering. The original model/trainer source files were preserved.

## Development results

Every row uses one common criterion:

`0.5 × (patient-weighted validation FVC MSE / training-only persistence MSE + validation obstruction BCE / ln(2))`.

The FVC normalizer is 230.6084455 mL and the BCE normalizer is `ln(2)`. Epoch zero is eligible in each new run, so keeping the incoming weights is a valid outcome. The source row reports its historical selected epoch and parameter count; its added epochs/updates are zero.

| Experiment | Added epochs / updates | Selected epoch | Trainable parameters | FVC MAE (mL) | FVC RMSE (mL) | Obstruction AUROC | Obstruction BCE | Common score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original best weights | 0 / 0 | 5 | 2,754,178 | 167.513669 | 242.759511 | 0.916144 | 0.351083911 | 0.807333027 |
| Lower-LR continuation | 15 / 120 | 0 | 2,754,178 | 167.513669 | 242.759511 | 0.916144 | 0.351083911 | 0.807333027 |
| Numeric query, frozen transformer | 20 / 160 | 0 | 212,164 | 167.513669 | 242.759511 | 0.916144 | 0.351083911 | 0.807333027 |
| Numeric query + LoRA | 21 / 168 | 1 | 1,817,796 | 167.513210 | 242.757823 | 0.916144 | 0.351083424 | 0.807324968 |

The lower-learning-rate continuation and frozen-transformer numerical fusion both selected epoch zero. The LoRA numerical fusion selected epoch 1, changing the common score from 0.807333027 to 0.807324968, with essentially unchanged FVC error and obstruction ranking. That minute development change does not establish a useful predictive gain. The already selected head-only model's score was 0.807315194, so the root selection retained that earlier model rather than promoting these continued fits. No new test evaluation was used for this decision.

The training curves show training loss improving while validation error worsens after the initial updates. Dashed training curves are stochastic batch averages with dropout and repeated task-balanced sampling; they are not deterministic, independently evaluated training-cohort metrics. FVC training curves are converted using each run's actual fitted loss scale. The comparison script does not perform global model selection.

!Training and validation curves

Artifacts: comparison and audit, publication-format PDF, report generator, continuation plan.

## Verification and inference

The report audited **32 distributed rank receipts**: eight from the source run and 24 from the three new experiments. All frozen base weights remained identical, the source checkpoint hashes remained intact, trained parameters changed, and the eight ranks agreed on final trained weights within each fit. Adapter changes matched the configured frozen versus trainable setting. Numeric preprocessing records exactly matched the training patient IDs, excluded validation IDs, and contained finite positive scales. Selected and final correction-head weights are recorded separately, so a selected epoch-zero model is not misrepresented as a learned new correction. These byte and gradient checks verify implementation, not clinical benefit.

The complete project suite passed **245 tests**, recorded in the continued-training test log. CUDA inference examples for the best continued experiment are saved for fibrosis and obstruction. To inspect that experimental checkpoint explicitly, choose a new output path:

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python scripts/predict_lung_continued.py \
  --checkpoint checkpoints/shared_lung_continued_fusion_lora/best \
  --record-json results/shared_lung_v1/demos/fibrosis_input.json \
  --output /tmp/fibrosis_numeric_query_prediction.json --device cuda:0
```

For the obstruction task, replace the input with `results/shared_lung_v1/demos/copd_input.json`. Without an explicit `--checkpoint`, the CLI follows the root selection receipt and uses the retained prior checkpoint. It rebuilds target-free inputs, emits only the relevant task output, identifies unsupported extrapolation and reports checkpoint provenance. A four-training-standard-deviation input flag is a research support heuristic, not a clinically validated cutoff.

**No uncertainty calibration is attached to these continued weights.** Bands calibrated for an earlier predictor must not be reused with changed parameters, and no new calibration cohort was opened here. A fresh independent evaluation and suitable calibration design would be needed to support new generalization or probability/interval claims. The obstruction endpoint remains post-bronchodilator FEV1/FVC below 0.70 in the indicated/completed testing subgroup; the model does not establish population screening, CT-based COPD diagnosis, a PPF diagnosis or a treatment policy.
