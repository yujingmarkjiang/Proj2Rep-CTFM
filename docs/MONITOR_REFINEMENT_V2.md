# Training-only monitoring refinement v2

The new experiment improves the rigor of the monitoring comparison by excluding each outer-fold patient from **every associated fitted component**. The proposed time-aware correction is retained as an experimental model: it beats the static prior internally but **does not beat the stronger GP/convex controls**. It is not promoted to the existing prediction command or model registry.

## Question and fixed method

Can a small, conservative update improve forecasts after one available follow-up PFT without making an unstable slope estimate from a short measurement interval?

The correction adds a fraction of the latest observed innovation to the original baseline forecast:

```text
forecast = static_forecast + gain × reliability × recency × latest_innovation
latest_innovation = latest_FVC − static_forecast_at_latest_PFT
reliability = elapsed_update_weeks² / (elapsed_update_weeks² + reliability_weeks²)
recency = exp(−weeks_after_latest_PFT / decay_weeks), or 1 without decay
```

The locked budget contains thirteen gates: exact static fallback, then gains 0.5/1.0 × reliability constants 0/8/26 weeks × decay of 26 weeks/none. Inner patient-fold mean absolute error selects the gate using a one-standard-error simplicity rule, favoring smaller corrections and stronger temporal shrinkage. This rule is a selection heuristic, not a confidence interval.

Four static candidates are considered inside each applicable fitting set: clinical linear ridge and three regularized variants using the original frozen Qwen3-1.7B, NV-Reason-CT and GLINT feature banks. Clinical scaling, image scaling/PCA, regression weights and candidate selection are refitted within that set. No encoder weights change. Eight GP covariance candidates and a fixed-penalty convex comparator are fitted within the same allowed patients.

## Evaluation boundaries

Only the **65 existing fitting fibrosis patients** enter this experiment. Five outer patient folds assess the pipeline. Each outer fitting set has four inner gate folds; each nuisance pipeline reselects its static prior in three further patient folds. GP covariance and convex weights are refitted without the relevant held-out patients. The final full-65 checkpoint is fitted separately after outer predictions are fixed.

This required 30 fitted nuisance pipelines, 420 CUDA prior solves and 240 CUDA covariance candidate fits on GPU 3. The run completed in about 13.4 seconds using cached frozen features. Both update counts use the same 65 patients and 321 future measurements, beginning at each patient's third ordered follow-up. Only the first one or two earlier measurements enter the update.

The 29 reused development patients, historical calibration/test/stress rows and external outcomes are not loaded by this workflow. Candidate families are historically informed by earlier development; these results therefore remain conditional internal development evidence. Inner fitting errors and full-65 fitted-model errors are not presented as unbiased performance estimates.

## Locked outer-fold results

Values are equal-patient mean-visit MAE in mL; lower is better.

| Available follow-up PFTs | Static | Latest FVC | GP | Convex comparator | New temporal correction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 165.59 | 151.58 | **134.39** | 135.34 | 144.57 |
| 2 | 165.59 | 133.26 | 123.02 | **122.96** | 138.65 |

The new correction is worse than GP by 10.19 mL after one update and 15.63 mL after two. This supports retaining the stronger controls rather than claiming a new best model. The final one-update gate uses gain 0.5 with 26-week decay; the two-update gate uses gain 0.5 without decay. Both select zero additional reliability-time shrinkage. The final static selector chooses clinical ridge; one of five outer folds instead selects the Qwen/NV/GLINT prior.

Post-lock GP interval diagnostics show equal-patient mean pointwise coverage of **91.69% / 93.15%** for nominal 90% bands after one/two updates, with mean widths **604.75 / 561.01 mL**. These are model-based GP observation bands in training-patient outer folds. They are not calibrated clinical guarantees, simultaneous trajectory bands, or intervals for the new/convex point forecasts. Forecast-gap error tables are descriptive and did not change fitting or candidate selection.

## Artifacts and checks

- Locked protocol, summary, outer fold receipts, and diagnostic audit.
- [Configuration](../configs/monitor_refinement_v2.json), [training script](../scripts/train_monitor_refinement_v2.py), and [model implementation](../src/lungct/monitor_refinement_v2.py).
- `checkpoints/monitor_refinement_v2` contains the new prior, covariance and gate state. `MonitorRefinementV2.load` verifies all saved state hashes; direct and loaded inference agree exactly.
- Eight focused tests pass, including future-field isolation, observation-clock rejection, temporal shrinkage, conservative selection, load parity and tamper rejection. The post-lock audit passes 160 exclusion/replay checks. Scoped Ruff passes.

All v1 source, checkpoints, results and active inference routing remain unchanged. The v2 point-forecast policy needs independent evaluation before any clinical or external-generalization claim.
