# Regularized frozen-feature forecasting

The new regularized adapters substantially reduce the earlier neural fusion model's fitting/validation gap. Training-only model selection still does not establish an advantage over the clinical ridge reference. On the repeatedly used 29-patient development validation cohort, NV + GLINT achieves **168.34 mL** future FVC MAE, versus the previous fixed-step neural fusion's **241.87 mL** and the clinical reference's **167.49 mL**. Adding the original pretrained Qwen text representation gives **168.04 mL**; the larger nnFoundation image encoder does not improve the matched result.

These results preserve all earlier models and data. They are development evidence on the same 65 fitting and 29 validation OSIC patients, not a new independent clinical test. No old test or calibration outcomes are opened.

## What changed

The head is an anchored annual FVC slope estimated by separately regularized clinical and pretrained-feature kernels. It uses nine baseline physiological/demographic/timing values and frozen foundation representations. Forecasts remain anchored at the actual baseline PFT: `baseline_FVC + elapsed_years × slope`. Future visits are used only to fit or score the head. Patient IDs, source paths, supplied free text, future measurements and existing fitted task-head outputs are excluded from prediction features.

The supervised shared Qwen model was already fitted on all 65 patients, so its cached representations would leak downstream fitting outcomes into inner validation folds. This experiment excludes that model. The expanded run instead includes a separate **original Qwen3-1.7B foundation-text bank**, without LoRA or supervised OSIC task heads, encoded from the allowed baseline clinical prompt. The bank manifest records zero trainable parameters, unchanged weights/buffers, and no outcome inputs.

The frozen image banks are NV-Reason, GLINT, DALE-2S and RadFinder. A second, prespecified expanded grid adds nnFoundationViT's native 9,504-dimensional representation and the 4,096-dimensional original Qwen baseline-text representation. nnFoundation's executed encoder contains 551,364,704 parameters; its complete upstream masked-autoencoder checkpoint also includes unused decoder parameters. The original and expanded grids and the expanded ensemble definition were fixed before their new validation evaluations in the grid prespecification and ensemble extension.

The clinical kernel is linear, including a penalized intercept, or an RBF clinical-only control. Image/text banks use fold-fitted standardized PCA scores with a linear or median-bandwidth RBF kernel. Clinical and representation penalties are separate. Multiple banks contribute equally to their feature-kernel block. Missing any required bank uses an **exact separately fitted clinical-kernel fallback**, with an explicit flag; partially nonfinite arrays are rejected. This fallback is an implementation guarantee, not a clinical missing-data accuracy claim.

## Selection and weighting

Five outer patient folds estimate the full selection procedure. Each outer training set has 52 patients and runs four inner patient folds. The final 65-patient model uses five-fold selection. All clinical scaling, PCA, PCA-score scaling and RBF bandwidths are fitted independently inside each fitting fold. Every PCA fit uses 16 components, with candidates selecting either the first four or all 16, so the final estimator matches the one evaluated by CV.

The fitting objective gives each patient equal total weight and each future visit equal weight within that patient. For elapsed times `t` and observed FVC changes in liters `delta`, the slope sufficient statistics are `w = mean(t²)` and `z = mean(t × delta) / w`. Batched float64 CUDA dual-kernel solves fit the heads. CV scores are the equal-patient means of actual future-visit absolute FVC errors, rather than slope error.

The first grid has 588 candidates. The expanded grid has 1,260 candidates covering thirteen predefined bank sets, two PCA widths, linear/RBF feature kernels and separate ridge penalties. Both include genuine zero-representation clinical-only candidates. A conservative one-standard-error heuristic uses the best candidate's across-fold mean-error standard error; eligible models prefer fewer banks, linear kernels, fewer PCs and stronger shrinkage. That heuristic is not a confidence interval.

Every outer selected model is saved. Before any new validation outcome is read, the script saves the full-65 selection and all predefined family choices, hashes that selection lock, and fits the corresponding final models. The expanded study additionally prespecifies the equal mean of its five outer selected models. Its between-fit slope SD is descriptive fitting variability, not a predictive interval or calibrated uncertainty.

## Measured results

All rows below use the same 65/29 patient split and equal-patient FVC MAE in mL. Each bank-family candidate is selected by training-only CV within that predefined family. Their final training-CV minima are selection scores and should not be interpreted as independent performance estimates.

| Expanded-grid model | Fitting MAE | Existing validation MAE |
|---|---:|---:|
| Conservative global CV selection: clinical linear, alpha 100 | 158.72 | 179.12 |
| Minimum training-CV score: DALE-2S RBF | 140.85 | 170.40 |
| NV + GLINT RBF | 140.82 | 168.34 |
| NV + GLINT + nnFoundation RBF | 141.01 | 168.70 |
| All five image encoders | 141.24 | 169.44 |
| Original Qwen baseline text only | 147.42 | 169.55 |
| Original Qwen + NV + GLINT | 141.53 | 168.04 |
| Original Qwen + nnFoundation | 146.32 | 169.47 |
| Original Qwen + all five image encoders | 141.50 | 169.05 |
| Prespecified five-outer-model ensemble | Not an honest fitting score | 177.16 |
| Historical clinical ridge reference, alpha 1 | 147.60 | **167.49** |

The honest nested outer-CV MAE is **159.91 mL** for the four-encoder grid and **158.23 mL** for the expanded grid. Every outer selector chooses a clinical-only model; the expanded grid changes one fold's chosen clinical penalty. This is not evidence that the new encoder representations caused an improvement. The full-65 one-SE selector also chooses the clinical-only alpha-100 model. No representation family improves on the clinical reference on the existing validation patients, and the new selected research model should not replace that reference based on these results.

!Training-only selected regularized forecasts

Scientific PDF, expanded summary, original summary, nested OOF patient predictions, all candidate OOF scores.

The first run performed 14,700 batched CUDA candidate fits in 8.32 seconds; the expanded run performed 31,500 in 12.71 seconds, plus small final/outer selected-model fits. These are closed-form regression solves, not gradient optimizer updates. No pretrained weights were updated. The 65 patients provide 451 future targets and the 29 validation patients provide 206. Foundation-training lineage remains qualified as described in the [encoder audit](ENCODER_UPGRADE_AUDIT.md).

## Artifacts and inference

Final models live under `checkpoints/regularized_fusion_v2/`. Useful named roles are `selected_cv`, `clinical_reference_alpha1`, `nv_glint_cv`, `nnfoundation_cv`, `nv_glint_nnfoundation_cv`, `qwen_nv_glint_cv` and `qwen_all_five_images_cv`. Every standard role contains `model.npz`, `model_config.json` and a training-only `training_support.json`. The support artifact reports observed clinical ranges and distance from the fitting reference; it is not calibrated reliability or clinical eligibility.

`RegularizedFusionPredictor.load(directory)` verifies the numerical state's SHA and exposes:

- `.slopes(records, bank_features)`: annual FVC slopes, availability and exact clinical-fallback flags.
- `.predict(records, bank_features, elapsed_years)`: baseline-anchored forecasts at shared or patient-specific times.
- `.candidate`: the saved bank set and penalties.
- `.metadata`: pinned bank revisions/dimensions/modalities, fitting IDs and source receipts.

`bank_features` maps each required bank name to an array with one row per input record. A missing bank or whole-row NaN invokes clinical fallback; IDs never discover features. Extra unused banks are ignored. The separate `crossfit_ensemble/model_config.json` lists five checkpoint members and their hashes. Its dispersion must remain descriptive.

Reproduce the experiments:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/train_regularized_fusion.py \
  --config configs/regularized_fusion.json --device cuda:0

PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/train_regularized_fusion_v2.py \
  --config configs/regularized_fusion_v2.json --device cuda:0
```

Use fresh result/checkpoint paths to rerun; existing locked runs are protected. The v1 audit and expanded audit verify source locks, patient-disjoint outer models, frozen array checksums, save/load forecast replay and target-poison invariance. This implementation covers OSIC fibrosis forecasting; it adds no paired-CT COPD or independent external prognostic validation.
