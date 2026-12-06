# Continuous diagnostics of frozen FVC forecasts

`src/lungct/fvc_calibration_v2.py` adds evaluation diagnostics without changing the model or any forecast. It takes matched, observed FVC values and previously frozen predictions. It reads no files, loads no checkpoint, selects no encoder and performs no model recalibration. The observed-on-predicted regression is a descriptive evaluation statistic; its coefficients are never applied to patients' forecasts.

```python
from lungct.fvc_calibration_v2 import continuous_fvc_diagnostics

report = continuous_fvc_diagnostics(
    actual_ml, predicted_ml, sites,
    seed=20261115, repetitions=2000,
)
```

Inputs must contain exactly one matched row per independent patient. The caller verifies unique patient identities and selects the fixed-horizon outcome after prediction locking. Repeated visits cannot be passed as independent patients. Missing/nonfinite values, unmatched arrays, masked values and unsupported site identifiers raise an error; no rows are silently deleted. Actual FVC must be positive. A nonpositive model prediction remains visible as an error and is counted explicitly.

## Statistics and residual support

`point` reports MAE, RMSE, mean observed/predicted FVC and signed error. `mean_prediction_minus_observed_ml` is positive for overprediction. `calibration_in_the_large_observed_minus_predicted_ml` has the opposite sign and ideal value zero. These mean differences must not be confused with the intercept in a regression with a freely estimated slope.

`point.ols_observed_on_predicted` fits `observed = intercept + slope × predicted`, with ideal intercept zero and slope one. The fit uses centered/scaled computations for numerical stability. At least three patients and distinguishable predictions are needed; constant or numerically indistinguishable predictions return `null` slope and intercept. A constant observed outcome can still have an identifiable zero slope. The residual SD around this diagnostic line is distinct from the frozen model's RMSE. The intercept may refer to a zero FVC outside the observed prediction range and should be interpreted with the slope and scatter plot.

`residual_pattern` reports counts and observed/predicted/error means in fixed prediction bins with cut points 1,000, 2,000, 3,000, 4,000 and 5,000 mL. Lower bounds are inclusive and upper bounds exclusive; tails are open and empty bins retain `null` means. These bins are descriptive. Changing their cut points requires a predeclared analysis decision, not selection after viewing outcomes. `support` records the evaluated prediction/outcome ranges, unique predictions, site counts and nonpositive predictions. It is an evaluation-range summary, not a calibrated out-of-distribution score or a check against the training population. Do not extrapolate the diagnostic line outside the observed prediction range.

The module also supplies descriptive point statistics by site. It does not infer representative hospital effects from a small set of observed sites.

## Patient bootstrap and suppression

Bootstrap draws resample whole patients. When sites are supplied, each site's original patient count is preserved, so the pooled result targets the observed patient-weighted site mixture. It does not weight sites equally or estimate transport to future hospitals. Without site labels, patients are sampled from one pooled cohort and no hospital-level inference is possible.

The output contains percentile 95% intervals for mean bias, MAE, RMSE and, when estimable, the diagnostic OLS coefficients. The default is 2,000 seeded draws. Zero disables uncertainty explicitly; a positive request requires at least 200 draws. All intervals are suppressed with fewer than 20 patients or **any** singleton site. This is an engineering safeguard against plainly uninformative resampling, not evidence that 20 patients provide adequate clinical precision. The minimum can be raised but not lowered. Intervals remain unstable in small or unrepresentative cohorts even above that threshold.

Constant predictors or too many degenerate resamples suppress OLS coefficient intervals while retaining estimable accuracy/bias intervals. At least 95% of bootstrap draws must identify the OLS slope; the output reports valid/completed draw counts. These guard thresholds are explicit analysis choices and must be locked before evaluation. Confidence intervals concern population evaluation statistics; they are not individual FVC prediction intervals. A narrow interval between similar prediction strategies does not establish useful absolute accuracy or clinical benefit.

The [BMJ external-validation guidance](https://www.bmj.com/content/384/bmj-2023-074820) recommends evaluating calibration across the prediction range and displaying observed versus predicted values, alongside summary measures. This module supplies a linear summary and fixed-bin residual descriptions, which can miss nonlinear miscalibration and do not replace a justified flexible calibration curve. The [continuous-outcome validation sample-size paper](https://onlinelibrary.wiley.com/doi/10.1002/sim.8766) explains that precision of calibration measures needs separate planning. The current paired-MAE precision scenarios do not establish adequate precision for these calibration statistics.

All diagnostics are conditional on the supplied observed outcomes and prediction-success subset. They do not correct informative missing PFTs, death, transplant, model-selection reuse or participant overlap. Missingness analyses and operational failure denominators remain separate. Any subsequent recalibration would constitute model updating and require a distinct updating dataset plus further untouched evaluation; this module performs none.

## Verification

`tests/test_fvc_calibration_v2.py` uses only synthetic arrays. It checks a known analytic calibration line, bias sign, consistent unit scaling, constant/nearconstant predictors, constant outcomes, fixed-bin boundaries, patient weighting under unequal site sizes, singleton/tiny-sample interval suppression, degenerate bootstrap fits, reproducibility, immutable inputs and explicit failures for missing or malformed arrays. No real cohort or held-out clinical outcomes are read.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_fvc_calibration_v2.py
```
