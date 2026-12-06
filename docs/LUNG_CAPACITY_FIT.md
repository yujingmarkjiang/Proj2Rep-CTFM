# Deliberate model-capacity experiment

This run follows the explicit preference that substantial overfitting is acceptable. It fits the existing training patients for all **200 epochs / 1600 optimizer updates on eight GPUs**, with no early stopping. Training-selected, validation-selected and final checkpoints are separate.

The source is the fitted numeric-query plus LoRA checkpoint from the preceding continuation. All saved task weights, adapter weights, numeric preprocessing and clinical priors are warm-started. AdamW and its cosine schedule are restarted because the source best weights have no matching optimizer state. Pretrained foundation weights remain frozen; LoRA and all small task modules train. Dropout, modality dropout, weight decay and the residual-size penalty are disabled for this capacity experiment.

The data partitions stay fixed: 65 OSIC fibrosis training patients and 253 NHANES obstruction training patients, versus 29 fibrosis and 233 obstruction validation patients. Calibration, previous test patients and later-cycle test outcomes are not read. The validation set has prior research exposure and is descriptive evidence here. Strong training fit does not establish clinical utility or generalization.

The FVC head predicts one baseline-anchored linear slope per patient. Even perfect identification of each training patient's least-squares slope cannot match all repeated/noisy visit measurements. The report therefore includes an analytic training-only FVC squared-error floor alongside actual fitted error; this is an outcome-informed fit bound, not a deployable forecast or validation result.

Artifacts after completion:

- Capacity summary and audit
- Full trace
- Train/validation curves
- Analytic training-only FVC bound
- Training-fit export: `checkpoints/lung_capacity_fit/best_training`
- Validation-reference export: `checkpoints/lung_capacity_fit/best_validation`
- Final weights: `checkpoints/lung_capacity_fit/last`
- [Configuration](../configs/lung_capacity_fit.json)

The new inference helper can load any of these checkpoints on a GPU. It does not reuse uncertainty intervals from an older model:

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python scripts/predict_lung_continued.py \
  --checkpoint checkpoints/lung_capacity_fit/best_training \
  --record-json results/shared_lung_v1/demos/copd_input.json \
  --output /tmp/copd_capacity_prediction.json --device cuda:0
```

## Completed fit

All 200 epochs and 1600 updates completed. Training-selected epoch **189** and validation-selected epoch **0** are retained separately.

| Metric | Training at fit-selected checkpoint | Validation at the same checkpoint |
| --- | ---: | ---: |
| FVC equal-patient MAE | 98.80 mL | 183.54 mL |
| COPD AUROC | 1.0000 | 0.8516 |
| COPD cross-entropy | 0.00008751 | 1.5494 |
| COPD accuracy at 0.5 | 100.0% | 77.7% |

The analytic single-slope training RMSE floor is **138.312 mL**; the fit-selected model reaches **138.315 mL**. This means the current FVC output form is effectively saturated on the training patients. COPD training labels are memorized, while the separate validation gap remains substantial. Foundation parameters and all configured frozen weights were unchanged on every GPU rank; saved numeric preprocessing and priors match the source checkpoint exactly.
