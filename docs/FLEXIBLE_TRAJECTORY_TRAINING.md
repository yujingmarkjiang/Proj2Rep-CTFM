# Bounded FVC curve-head adaptation

The current shared pretrained model had nearly reached the fitting limit of its single baseline-anchored FVC slope: expanded-training RMSE 129.57 mL versus the per-patient least-squares linear floor 129.54 mL. More updates could not remove nonlinear and noisy within-patient visit differences with one slope.

This experiment keeps the full Qwen/LoRA/clinical/CT parent fixed and adds a small FVC residual-curve head. It predicts four residual levels at 0.25, 0.5, 0.75 and 1.0 years after the actual baseline measurement. Linear nodal interpolation gives zero correction at baseline; levels are bounded to ±2 liters by a scaled tanh. This is a numerical capacity guard, not a validated physiological or clinical threshold. Beyond the last knot the residual remains constant while the parent slope continues. That extrapolation is separately labelled unsupported by the curve knots.

The new head receives the parent's frozen 2,048-dimensional numeric-query representation and 32 explicit numeric/missingness/task features. Its architecture is 2080→64(tanh)→4, with 133,444 parameters. Zero output initialization reproduces the frozen parent for identical input text. No parent parameters, COPD head weights or upstream image encoder weights are updated. The existing 570 fitting records and 262 validation records are unchanged; old calibration/stress/temporal-test records are not opened.

All eight GPUs encode their input shards once, then train only the curve head from cached representations. The run completes 200 full epochs and 2,800 optimizer updates without early stopping. Best-training, best-validation and final checkpoints remain separate under `checkpoints/flexible_trajectory/`.

| Result | Observed value |
| --- | --- |
| Training FVC MAE at fit-selected epoch198 | 25.90mL |
| Training FVC RMSE at fit-selected epoch198 | 61.54mL |
| Analytic linear per-patient training RMSE floor | 129.54mL |
| Analytic bounded nodal per-patient training RMSE floor | 61.33mL |
| Same fit-selected checkpoint validation FVC MAE | 198.72mL |
| Validation-selected epoch | 0: no learned curve correction |

The curve head fits the training observations much more closely, nearly reaching its new representation's oracle floor. Validation did not improve. Oracle coefficients are solved from each patient's training outcomes and are not deployable predictors or validation estimates. The experiment demonstrates fitting capacity rather than clinical generalization.

The safe input route rebuilds prompts from allowed baseline/pre-test fields. It normalizes some age/sex numeric types to floats, whereas historical training prompts serialized the original record types. This changes token strings such as `51` to `51.0`. Therefore the old raw-prompt COPD metrics must not be labelled numerically identical to the new safe-input metrics. Within the new canonical input pipeline, every COPD logit is exactly unchanged across all 201 evaluated epochs. On that route, fitting COPD AUROC is 0.9983 and validation AUROC 0.8413. Parent weights are byte-identical; these differences from historical metrics are input-serialization differences, not a classifier optimization result.

The saved checkpoint contains only the curve head and a SHA-pinned reference to its frozen parent checkpoint. New uncertainty bands are not attached; old-model calibrated intervals do not apply automatically. The current study has previous development-set exposure and no new independent clinical evaluation.

Artifacts: [training configuration](../configs/flexible_trajectory.json), run summary, full receipt, audit, training curves, training-only oracle, [new model module](../src/lungct/flexible_trajectory.py), [trainer](../scripts/train_flexible_trajectory.py).
