# Training-only dynamic forecast blend

Two tiny convex heads combine an existing static prior, latest-FVC persistence and the Gaussian-process updated forecast after one or two available follow-up measurements. Weights are nonnegative and sum to one. All methods are evaluated on exactly the same 29 reused validation patients and 148 future observations, starting at ordered future target index2. No subsequent FVC enters the current history.

## Fitting scope

The heads use 65 fitting patients, held-out-patient-fold static priors from the earlier nested study, and a monitoring covariance fitted on all 65 fitting patients. Consequently the blend fitting errors are **not unbiased OOF estimates**. The entire covariance and blend pipeline excludes validation fitting; protocol and fitted weights were locked before validation replay. This is a repeated development cohort, not a new independent clinical evaluation.

The fixed objective is equal-patient mean-visit absolute FVC error in liters plus 0.001 times squared distance from uniform weights. Absolute loss is smoothed at 0.000001 liters (0.001mL) for deterministic constrained optimization. There is no penalty search or validation tuning. Six stored weights have only four independent simplex degrees of freedom.

## Fixed learned weights

| Available follow-ups | Static prior | Latest FVC | GP updated |
|---|---:|---:|---:|
| 1 | 0.010038 | 0.000000 | 0.989962 |
| 2 | 0.000000 | 0.237250 | 0.762750 |

## Matched development results

| Prior / updates | Static MAE | Latest-FVC MAE | GP MAE | Blend MAE | Blend RMSE |
|---|---:|---:|---:|---:|---:|
| clinical, 1 | 174.43 | 229.68 | 198.01 | 197.54 | 308.69 |
| clinical, 2 | 174.43 | 157.71 | 161.24 | 153.83 | 210.21 |
| fusion, 1 | 174.44 | 229.68 | 193.78 | 193.39 | 304.11 |
| fusion, 2 | 174.44 | 157.71 | 158.19 | 152.26 | 212.11 |

With the original-Qwen/NV/GLINT prior and two updates, the blend improves the point-estimate MAE to 152.26 mL from 157.71 mL for latest-FVC persistence and 158.19 mL for the GP update. The paired patient MAE difference versus latest FVC is -5.45 mL, 95% bootstrap interval [-34.96,28.38]; versus GP it is-5.93mL,[-20.45,5.01]. Both intervals include zero. After only one update the blend remains substantially worse than the static prior, so the study does not justify a universal update policy or clinical superiority claim.

!Matched dynamic-blend replay

Scientific PDF, complete results, artifact audit.

## Inference

`DynamicBlend.load('checkpoints/dynamic_blend_v1')` verifies the fitted weights and pinned monitoring checkpoint. Its public `.monitor` provides the Gaussian component for separately labelled diagnostics. `.predict(record,prior_slope,observations,weeks,assessment_week)` accepts exactly one or two explicit, available PFT updates and returns the mixture point forecast, named weights and each component forecast. Future or duplicate observation times are rejected. GP-component bands are **not** returned as mixture uncertainty intervals; blend calibration and clinical coverage remain unestablished.

The baseline record's future fields, free text and identifiers do not affect inference. The new source, config, checkpoint and results are separate from all previous experiments.
