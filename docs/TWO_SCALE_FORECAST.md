# Baseline-anchored two-scale FVC forecasting

This experiment isolates temporal flexibility while keeping the current65 fitting/29 reused-validation OSIC patients, baseline clinical allowlist and patient-weighted future observations fixed. It does not train or use a downstream-fitted Qwen representation. No old test or calibration outcomes are read.

The candidate curve is `FVC(t) = baseline_FVC + 1000*(annual_slope*t + transient_level*(1-exp(-t/tau)))`, with time in years from the **actual baseline PFT**, not from CT or a later assessment. Its baseline value is exact, the transient term saturates, and the annual term continues. The transient term is a numerical forecasting basis; it does not identify noise, biological recovery or a treatment effect. Nonmonotonic forecasts are permitted.

## Prespecified fitting and selection

The153 configurations include persistence, ridge/Huber annual controls, and two-scale candidates with fixed4/13/26-week time constants. Annual penalties are0.1/1/10/100; transient penalties are10/100/1000. The transient level uses either a single intercept or the same nine baseline clinical variables and intercept as the annual component. All intercepts are penalized, matching the previous fixed alpha1 clinical reference. Baseline clinical scaling is refitted inside every fold. Every patient contributes the **mean** loss over their actual future visits; Huber loss uses a fixed0.2-liter threshold and analytic gradients.

Five outer patient folds estimate the full minimum-OOF selector; each outer fitting set repeats four inner folds. A separate five-fold search on all65 fitting patients selects the final model. Fold seeds match the prior regularized-fusion protocol. The minimum OOF patient MAE is primary; a one-standard-error complexity preference is secondary and is not a confidence interval. Protocol, candidates, source hashes, folds, selected configuration and final fitted weights were locked before validation outcomes were opened. All451 fitting and206 validation observations are retained, including legitimate baseline-relative times beyond one year.

## Measured development results

| Role | Fitting MAE (mL) | OOF MAE used for selection (mL) | Reused-validation MAE (mL) |
|---|---:|---:|---:|
| Clinical alpha1 | 147.60 | 159.54 | 167.49 |
| Annual CV | 148.60 | 155.69 | 169.77 |
| Two-scale CV | 149.07 | 150.81 | 169.50 |
| Primary CV | 149.07 | 150.81 | 169.50 |
| One-SE | 162.21 | 162.21 | 182.24 |
| Persistence | 162.21 | 162.21 | 182.24 |

The honest nested-selector OOF MAE is **150.98mL**. Selection-OOF minima in the table are optimistic because those same values choose hyperparameters. The primary selected configuration is `{"candidate_id": "b1bfa854d61dce5e", "kind": "two_scale", "loss": "ridge", "slope_alpha": 100.0, "tau_weeks": 13.0, "transient_alpha": 10.0, "transient_features": "intercept"}`. The best two-scale configuration chosen solely inside fitting data is `{"candidate_id": "b1bfa854d61dce5e", "kind": "two_scale", "loss": "ridge", "slope_alpha": 100.0, "tau_weeks": 13.0, "transient_alpha": 10.0, "transient_features": "intercept"}`.

The primary reused-validation MAE is **169.50mL**, versus **167.49mL** for the fixed clinical reference. The best training-selected two-scale family scores **169.50mL**. These repeated development estimates do not establish prospective or independent clinical benefit, identify a disease mechanism, validate early COPD detection, or estimate treatment response.

!Two-scale fitting and reused-validation comparison

Scientific PDF, complete results, nested OOF predictions, artifact audit.

## Inference and reproducibility

`lungct.two_scale_forecast.TwoScaleForecaster.load(checkpoint)` verifies the state checksum and feature schema. `components(records)` returns annual slope in liters/year and transient level in liters; `predict(records, elapsed_years)` returns baseline-anchored mL forecasts at shared or patient-specific requested times. Inference ignores identifiers, outcomes, free text and fitted-prior overrides. The selected checkpoint is `checkpoints/forecast_two_scale_v1/selected_cv`; all other final roles and five nested models remain retained. Clinical support sidecars use fitting65 baseline rows only.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_two_scale_forecast.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/report_two_scale_forecast.py
```

Choose fresh output paths in a copied config for reruns; existing study outputs are protected. Execution completed **3825 candidate evaluations**, including **3800 actual CUDA FP64 ridge/Huber initialization solves**; Huber optimization runs on CPU. Persistence controls do not call a solver. The basis introduces at most20 fitted coefficients, without changing any foundation parameters.
