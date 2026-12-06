# Patient-cross-fitted forecast aggregation

This experiment tests whether a small convex ensemble can improve the fixed clinical reference while retaining the available pretrained encoders. The bases and selection rules were fixed before this run read the 29-patient development validation outcomes. It did not establish an improvement: the selected stack reaches **168.83 mL** future FVC MAE versus **167.49 mL** for the clinical reference.

## Fixed model bank

The eight literal bases are:

- Clinical linear ridge with penalties 1, 10 and 100, using the same nine baseline predictors as the preceding frozen-feature study.
- Five-feature harmonized clinical Huber regression, penalty 1000 and a 0.2-liter visit-level Huber constant.
- Frozen-feature clinical/image kernels for NV+GLINT, nnFoundation, original-Qwen+NV+GLINT, and all six foundation banks. Each uses 16 training-only PCA scores per bank, a linear clinical kernel with penalty 100, and an image RBF block with penalty 1 and fixed median-distance multiplier 0.5.

The original Qwen bank has no downstream OSIC adapter or task heads. The previously supervised Qwen parent is not used in cross-validation. No encoder weights change. The bases are literal values in [the protocol](../configs/stacked_forecast_v2.json); the script does not read an earlier globally selected model or earlier OOF predictions.

Every base predicts an annual slope. The ensemble forecast is baseline FVC plus elapsed years times its weighted annual slope. Weights are nonnegative and sum to one, so the model cannot extrapolate beyond the component slopes. This is an aggregation restriction, not a clinical plausibility guarantee.

The stack minimizes equal-patient mean-visit smoothed absolute forecast error. The smoothing constant is 0.05 liters. A quadratic penalty shrinks weights toward the fixed clinical ridge-1 vertex; penalties are 0, 0.001, 0.01, 0.1 and 1. The exact clinical vertex is also an explicit candidate. Optimization uses an analytic-gradient convex objective with two deterministic SLSQP starting points.

## Three levels of patient isolation

Five outer folds partition the 65 OSIC fitting patients into 52 fitting and 13 held patients. Inside each outer set of 52:

1. Four meta folds split it into 39 fitting and 13 held patients.
2. For each meta set of 39, three inner base folds train base models on 26 patients and produce OOF predictions for its 39. Those predictions alone fit each candidate stack's weights.
3. Bases refitted on those 39 predict the meta-held 13. These predictions select the shrinkage penalty using only the outer set of 52.
4. The selected stack is refitted using OOF base predictions for all 52; bases refitted on 52 then predict the outer-held 13.

Thus an outer patient's outcomes never enter that patient's bases, stack weights or penalty selection. Clinical normalization, image scaling and PCA are refitted in every base-training subset. Sixteen PCA components are feasible even in the innermost 26-patient sets. Each patient contributes their average future-visit loss, so patients with more visits do not dominate fitting.

After outer evaluation, the fixed-penalty outer prediction paths select a final penalty on the 65 fitting patients. Final weights use base OOF predictions on those 65; the eight bases are then refitted on all 65. The final selector, model configurations and weights are locked before the run reads validation outcomes. This is repeated development on the existing 65/29 split, not a fresh independent clinical evaluation.

The canonical run completed **688 GPU base fits**: 602 batched FP64 kernel solves plus 86 ridge initializations for CPU Huber fitting. It took about 22 seconds with bounded CPU threads and a B200. There are 86 distinct fitting subsets. No old test or calibration outcome partition is opened.

## Results

| Role | Fitting future FVC MAE | Reused validation future FVC MAE |
|---|---:|---:|
| Selected cross-fitted stack | 143.88 mL | 168.83 mL |
| Fixed clinical ridge-1 | 147.60 mL | **167.49 mL** |
| One-SE conservative stack | 147.60 mL | **167.49 mL** |
| Uniform eight-base average | 144.79 mL | 168.55 mL |

Final training-only selection chooses penalty zero and weights **38.87% robust clinical Huber plus 61.13% NV+GLINT**. Other weights are zero within numerical precision. These weights do not establish causal importance or clinical attribution.

The selected stack's nested outer OOF MAE is **154.91 mL**. The matched clinical reference under the same folds has **156.12 mL** OOF MAE. Do not compare this directly with earlier OOF scores from different fold seeds. Final full-training shrinkage selection has a minimum fixed-path OOF score of 153.55 mL; that optimized selection score is distinct from the nested pipeline estimate.

The matched nested OOF difference is **−1.21 mL**, with a descriptive paired-bootstrap interval **−4.49 to +2.20 mL**. It also includes no improvement; overlapping fold-fitted models do not supply independent clinical uncertainty guarantees.

On the reused validation cohort, the selected-minus-clinical paired MAE difference is **+1.35 mL**, with descriptive patient-bootstrap 95% interval **−7.67 to +11.82 mL**. Selected-stack RMSE is **249.62 mL**, compared with **243.05 mL** for the clinical reference. The conservative one-SE rule selects the exact clinical vertex. No superiority or new clinical recommendation follows.

!Stack weights and reused validation

Scientific PDF, metrics, paired nested comparison, source and fold audit.

## Saved inference

The selected artifact is `checkpoints/stacked_forecast_v2/selected`. `StackedForecastPredictor.load(path)` checks member configurations and their state hashes. Its `.slopes(records, bank_features)` returns the ensemble slope, component slopes, weights and flags indicating whether a positively weighted base needed its exact clinical fallback. `.predict(records, bank_features, elapsed_years)` adds baseline-anchored FVC forecasts.

Each regularized foundation base falls back to its own fitted clinical kernel when a required bank is unavailable. Other available bases retain their contributions. The flag is not a missing-modality accuracy guarantee. Final model roles include train-only baseline-support files and source checksums; these are descriptive fitting-data references, not calibrated reliability probabilities or prediction intervals.

For a fresh reproduction, copy the config and choose unused result/checkpoint directories, then run:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 .venv/bin/python \
  scripts/train_stacked_forecast_v2.py --config /path/to/fresh_config.json
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/report_stacked_forecast.py \
  --config /path/to/fresh_config.json
```

The original v1 artifacts are retained. Its fitting and locked evaluation completed, but a final bit-equality replay assertion rejected FP64 layout rounding. The separately versioned v2 changes only this numerical replay guard to **1e−8 mL/year**, repeats the same scientific protocol and exits normally. The selector, weights and saved validation predictions match v1; the measured maximum replay difference is only **2.78e−14 mL/year**. Version comparison.
