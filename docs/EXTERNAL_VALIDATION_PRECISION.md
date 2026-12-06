# External validation: draft precision and sample-size scenarios

This planning package supports the proposed question: **does baseline CT improve
26-week FVC forecasting beyond the same baseline clinical text and serial PFTs?**
It does not select a final cohort size, establish a clinically useful margin,
constitute external validation, or establish readiness for a journal. The
[draft protocol](../configs/external_validation_protocol_v1.json) still requires
clinical and external-cohort metadata review before its final lock.

## Endpoint and comparison

The landmark is the availability of the second distinct post-baseline follow-up
PFT. The model retains the original baseline PFT, baseline assessment clock and
frozen baseline image/text features; it conditions only on the two available
follow-up PFTs. It forecasts at the **nominal landmark + 26 weeks**, before the
date or value of a future PFT is available.

The outcome is one FVC measurement nearest that nominal date within an inclusive
±4-week window; ties select the earlier measurement. No interpolation is used.
The ±6-week window is a prespecified sensitivity, rather than a window selected
for better prediction errors. A comparison with an observation several weeks
from the nominal prediction includes timing mismatch as well as prediction
error. The future visit date does not move the forecast date.

The nominal forecast must remain within 52 weeks of the **initial assessment**
(`landmark_week` in the existing records), not 52 weeks of the baseline PFT.
This restriction is knowable at the prediction landmark. An observed outcome
within the allowed tolerance can fall after that support boundary; this is
reported and does not retrospectively alter prediction eligibility.

For patient i, the primary paired difference is

`d_i = |CT+text prediction_i − FVC_i| − |text prediction_i − FVC_i|`.

The estimand is the mean of these patient differences in mL; negative values
favor the CT-enabled model. Both arms use the same frozen Gaussian monitor and
two-update convex mixture. The CT/text prior is
`checkpoints/regularized_fusion_v2/qwen_nv_glint_cv`; its reference is
`checkpoints/regularized_fusion_v2/qwen_text_cv`. These are locked prediction
strategies with training-selected hyperparameters; their comparison is not a
causal effect of CT. The structured-clinical α1 reference is a secondary joint
CT-and-text comparison and is not substituted for the primary reference.

For the variable-horizon sensitivity, each patient's absolute errors are averaged
across that patient's matched future visits before calculating the paired
difference. A patient with more visits still contributes one analysis unit.

## Variability source and its limits

Only the 65 OSIC **training** patients' outcomes were opened. The reused
29-patient development validation, older test/calibration/QC partitions, COMET
outcomes and external cohort outcomes were not opened by this calculation.

The existing five-fold OOF archive contains slopes for the exact frozen prior
families. Patient identities, candidate identities and fold-exclusion receipts
are checked before replay. However, those families were selected using TRAIN65,
and the monitor and mixture nuisance parameters were fitted using all TRAIN65.
The replay is therefore a **descriptive variance proxy with development reuse**,
not an unbiased OOF performance estimate. Shared training folds also prevent
treating the replay errors as a fresh independent sample. The observed mean
difference is discarded for all precision and operating-characteristic scenarios.

| Training replay | Patients | Future outcomes | SD of primary patient paired difference |
| --- | ---: | ---: | ---: |
| Nominal 26 weeks, outcome ±4 weeks | 48 | 48 | 22.94 mL |
| Nominal 26 weeks, outcome ±6 weeks | 64 | 64 | 23.20 mL |
| All matched future visits after two updates | 65 | 321 | 10.66 mL |

The ±4 replay excludes 17 patients because available visits skip the specified
window; ±6 excludes one for that reason. No training patient is excluded by the
nominal support restriction, and no selected observed training target exceeds
the initial-assessment support boundary. All exclusions and patient identities
are recorded in `training_variability.json`. The joint CT/text versus
structured-clinical comparison has a larger ±4-week SD, 44.12 mL; it is reported
separately and is not the primary CT-increment variance.

The primary scenarios use SDs of **22.94, 34.41 and 45.88 mL**, respectively
1×, 1.5× and 2× the training proxy. These multipliers are sensitivity assumptions,
not upper confidence bounds or assurances that external variability lies in
this range. Different sites, case mix, scan quality, treatments and missingness
can change the distribution more substantially.

## Precision calculations

External-validation size should reflect the desired precision in the intended
population and performance measures, rather than a generic sample-count rule.
[Riley and colleagues' external-validation guidance](https://www.bmj.com/content/384/bmj-2023-074821)
supports this approach. The calculations here specifically address the paired
error difference; they do not replace separate planning for calibration and
other performance measures described for continuous outcomes by
[Archer and colleagues](https://onlinelibrary.wiley.com/doi/10.1002/sim.8766).

For independent patients, the anticipated two-sided 95% CI half-width is
`t_(N−1, .975) × SD(d) / sqrt(N)`. A bounded integer search finds the smallest
plug-in N meeting each candidate half-width. The resulting N is conditional on
the assumed SD and interval approximation; it is not a recommended study size.

| Assumed patient-difference SD | Candidate half-width ±5 mL: evaluable / recruit* | Candidate half-width ±10 mL: evaluable / recruit* |
| --- | ---: | ---: |
| 22.94 mL, 1× | 84 / 105 | 23 / 29 |
| 34.41 mL, 1.5× | 185 / 232 | 48 / 60 |
| 45.88 mL, 2× | 326 / 408 | 84 / 105 |

\*Illustrative 20% missing-outcome inflation, not a forecast of the cohort's
attrition. The complete table also includes 0% and 30% missingness and ±15,
±20 and ±30 mL precision scenarios. Small plug-in N values can arise when two
locked models make similar predictions; they do not establish reliable absolute
accuracy, calibration, subgroup performance or clinical utility.

## Site heterogeneity

Site scenarios assume 8 or 16 balanced sites and a paired-error-difference ICC
of 0.01 or 0.05. This ICC concerns `d_i`, not raw FVC or repeated measurements.
OSIC has not supplied a site-variance estimate for this plan. Under this assumed
random-site decomposition, `Var(mean d) = SD(d)^2 × [(1−ICC)/N + ICC/K]`,
where K is the number of sites. Intervals use `t_(K−1)` and the between-site
standard deviation of the simulated site means. Evaluable and recruitment
counts are rounded to balanced site totals, with at least two patients per site.

| Assumed SD, 8 sites, ICC 0.05 | Half-width ±5 mL: evaluable / recruit* | Half-width ±10 mL: evaluable / recruit* |
| --- | ---: | ---: |
| 1× | 424 / 536 | 40 / 56 |
| 1.5× | Unattainable with eight fixed sites | 112 / 144 |
| 2× | Unattainable with eight fixed sites | 424 / 536 |

Adding patients within the same small set of sites cannot eliminate an assumed
between-site component. At 2× SD, eight sites and ICC 0.05, the plug-in half-width
has a floor of approximately **8.58 mL** even as patient count grows. Site count,
imbalance, referral patterns and the target population must be reviewed using
external metadata. These balanced-site calculations do not justify extrapolating
to arbitrary future institutions. An actual site-aware analysis and its uncertainty
method must be frozen separately; these t intervals are planning approximations.

## Simulation and illustrative effects

The script centers the empirical patient differences, standardizes their
resampling variance, then samples whole patient differences with replacement.
For site scenarios it adds an assumed independent Gaussian site effect and uses
balanced site means. Each of 28 N/site scenarios runs 5,000 trials, with a fixed
seed. Scaling reuses the same random draws across the three SD assumptions.
The patient grid is 50, 100, 200, 300, 500, 1,000 and 2,000, rounded up to balanced
site totals where applicable. Simulated CI coverage, width quantiles, null
false-positive rates, benefit probabilities and Monte Carlo standard errors
are exported. Null two-sided coverage ranges from 94.06% to 95.56% in this run.

Assumed mean differences are **0, −5, −10 and −20 mL**. They are illustrative
statistical effects, not clinician-approved meaningful improvements. In the
independent-patient, 2× SD scenario, the chance that the 95% CI lies entirely
below zero is about 18% for an assumed −5 mL effect at N=100 and 33% at N=200.
For an assumed −10 mL effect it is about 57% and 87%, respectively. These are
conditional simulation results, not expected real-world performance or a promise
of success. Selecting the largest observed development improvement as the power
assumption would be inappropriate.

Missing-outcome inflation assumes non-informative loss. It cannot correct
informative deterioration, death, transplantation or unscheduled follow-up.
The denominator of all prediction-eligible patients and every outcome-availability
reason must be reported; an observed-FVC analysis alone does not describe the
full clinical population. The final clinical protocol needs explicit handling of
these intercurrent events and informative missingness before external outcomes
are examined.

An inconclusive superiority result is not evidence of equivalence. A meaningful
negative finding needs adequate precision and a clinician-approved allowable
error-difference margin tied to the proposed decision. A within-patient disease
progression threshold is not automatically a valid prediction-MAE margin. Both
clinical usefulness and equivalence margins remain `null`; no equivalence test
or claim is produced by this package.

## Reproduction and artifacts

The [planning configuration](../configs/external_validation_planning.json) pins
13 existing training/model input files by SHA-256. The run also records its
script/config identity and verifies that all pinned inputs remain unchanged.
It reads existing OOF priors and frozen monitoring weights; it does not refit
any model or launch an external prediction/evaluation.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/plan_external_validation.py \
  --output-dir results/external_validation_planning_replication
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_validation_precision.py
```

Use a fresh output path for replication; existing planning outputs are protected
against overwrite. CPU work is sufficient for these small simulations; replay
numerical-library threads are bounded at four. No GPU model inference or dataset
download is required.

Artifacts are in results/external_validation_planning:
`planning_lock.json`, `training_variability.json`, `precision_targets.csv`,
`operating_characteristics.csv`, `precision_scenarios.png/.pdf` and `summary.json`.
The standalone figure shows how assumed site variation can limit precision.
Seventeen targeted tests cover patient aggregation, forbidden partitions,
OOF patient exclusion, target-window/support rules, null centering and coverage,
variance sensitivity, recruitment rounding and the site precision floor.
