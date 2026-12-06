# Bounded trajectory model: preserved baseline serialization

The V2 checkpoint adds a nonlinear FVC trajectory head to the frozen pretrained shared model while preserving the historical baseline prompt serialization. Intake first validates and allowlists baseline clinical fields. It restores an original numeric int/float representation only when it exactly equals the validated value, then rebuilds the prompt. Supplied prompts, labels, future visits, post-test values and fitted-prior overrides are discarded. All 570 training and 262 validation baseline prompts match their original strings exactly.

The parent Qwen model, LoRA weights, CT projection, clinical adapters and COPD decision head remain fixed. The new 2080→64→4 head has 133,444 parameters. It predicts bounded residual FVC levels at 0.25, 0.5, 0.75 and 1 year; nodal interpolation anchors the correction to zero at the actual baseline. The ±2-liter bound guards numerical capacity and is not a clinical threshold. Forecasts after one year remain unsupported extrapolation.

All eight B200 GPUs encoded the frozen representations once and completed 200 full fitting epochs, 2,800 optimizer updates and no early stopping. The run took 30.42 seconds after model loading. Every rank's parent-weight SHA remained unchanged, all eight final head hashes matched, and the source checkpoint and input hashes passed audit.

| Metric | Frozen parent | Fit-selected V2, epoch 198 |
| --- | ---: | ---: |
| Training FVC MAE | 90.90 mL | 25.90 mL |
| Training FVC RMSE | 129.57 mL | 61.54 mL |
| Validation FVC MAE | 184.48 mL | 198.72 mL |
| Validation FVC RMSE | 266.43 mL | 277.42 mL |

The analytic per-patient bounded curve oracle reaches 61.33 mL training RMSE, compared with the previous linear oracle's 129.54 mL. These oracles use training outcomes to solve each patient's coefficients and are capacity diagnostics, not deployable predictors. COMET's almost exact training fit reflects memorization of sparse longitudinal observations. Validation favors epoch 0, so fitting improved substantially without evidence of better generalization.

Every COPD logit remains exactly fixed across all 201 V2 evaluations. Training COPD AUROC and accuracy are 1.0; validation AUROC is 0.85047 and accuracy 0.78112. V2 recovers the historical classifier behavior. Tiny differences in the reported BCE aggregation are below 1e-8. The first canonical-float run and all its code, checkpoints and measurements remain preserved in their original paths.

The complete model has 1,723,674,762 unique parameters including the 133,444 new parameters. The saved curve file occupies 534,064 bytes and refers to the SHA-pinned frozen parent. Its config requires `validated_numeric_type_preserving_v2`; the V2 loader rejects an incompatible intake protocol.

The same frozen parent also encoded 65 training and 29 validation OSIC records with `features_path=None` and the cached CT SHA removed before encoding. Their actual missing-CT masks are false. These baseline-only 2080-feature common caches let subsequent image-encoder comparisons use the same clinical representation without retaining NV CT information in another arm.

Artifacts: summary, audit, training curves, [configuration](../configs/flexible_trajectory_v2.json), [trainer](../scripts/train_flexible_trajectory_v2.py), [V2 input module](../src/lungct/flexible_trajectory_v2.py), common missing-CT receipt. Only the existing fitting and validation records were read; no calibration, stress or temporal-test outcomes were opened. This remains an exploratory model with development-set exposure and no new independent clinical evaluation.
