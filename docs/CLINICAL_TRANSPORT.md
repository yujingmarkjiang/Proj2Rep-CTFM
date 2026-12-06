# Clinical-only OSIC to COMET transport replay

A small clinical model was selected using only the 65 current OSIC fitting patients, then evaluated once on the 73 released COMET trajectories. COMET MAE was **179.06 mL versus 187.40 mL** for baseline-FVC persistence, but RMSE worsened and the paired MAE interval included zero. This is useful retrospective transport evidence, without a clinical superiority or independent-validation claim.

The new estimator never uses the downstream-fitted Qwen model, image features, future physiology, IDs or progression flags as predictors. This distinction matters because the expanded Qwen parent and earlier curve models already used every COMET trajectory for fitting. COMET is also an already explored public cohort. Saving a new selector before replay prevents that selector from using the replay outcomes; it does not make the dataset a fresh clinical test.

## Fixed inputs and selection

The five harmonized baseline features are FVC in liters, FVC percent predicted divided by 100, age divided by 100, recorded female sex and ever-smoking. OSIC current/former smoking categories are collapsed to ever-smoking; COMET's released ever-smoking field is used directly. Current versus former smoking is never invented for COMET. DLCO is not shared with OSIC here and is not imputed into this model. CT timing is not treated as a shared clinical covariate: COMET's origin is its study baseline, while each OSIC target uses elapsed time from its actual baseline PFT.

Every forecast has the form `baseline FVC + annual slope × elapsed years`. Baseline anchoring is exact. The model does not assume monotone disease improvement or estimate treatment benefit. It has six slope coefficients, including an intercept, and fits a five-column scaler on fitting patients only.

Before COMET outcomes were opened by the training script, the protocol fixed five shuffled patient folds, six penalties `[0.01, 0.1, 1, 10, 100, 1000]`, and two model families:

- Ridge minimizes the sum of each patient's mean squared future-visit error, with an unpenalized annual-slope intercept. Sufficient-statistic linear systems run in float64 on CUDA device 1.
- Visit-level Huber regression uses the same patient weighting and an unpenalized annual-slope intercept, with an explicit analytic-gradient convex optimizer on CPU. Its fixed 0.2-liter loss constant controls outlier influence; it is not a clinical deterioration threshold.

Each fold fits its own scaler and model. Selection uses mean patient future-FVC MAE across the 65 out-of-fold predictions, rather than slope error or a visit-weighted aggregate. The selector chose **Huber with penalty 1000**; its selection OOF MAE was **151.09 mL**. This is a model-selection score, not an unbiased nested-CV accuracy estimate. The selected full-OSIC model and selector were saved and hashed before opening the separate COMET target manifest. The saved selector remained byte-identical after evaluation. See the locked protocol, all 12 candidate CV results and the selector.

## Measured replay results

All metrics give each patient equal weight and average that patient's available future visits first. RMSE is the square root of mean patient mean-square error; bias is prediction minus observed FVC.

| Cohort and scope | Patients / visits | Selected MAE | Persistence MAE | Selected RMSE | Persistence RMSE | Selected bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OSIC fitting, in sample | 65 / 451 | 150.18 | 162.21 | 209.95 | 230.61 | +15.88 |
| Repeated OSIC validation | 29 / 206 | 169.84 | 182.24 | 250.25 | 270.65 | +21.73 |
| COMET retrospective transport | 73 / 195 | **179.06** | 187.40 | **281.67** | 279.35 | **−66.62** |

Values are mL. The COMET paired patient MAE difference, selected minus persistence, was **−8.34 mL**, with a descriptive 4,000-resample paired-patient 95% bootstrap interval of **[−33.59, +15.99] mL**. The corresponding reused-OSIC interval was **[−31.15, +6.19] mL**. Neither excludes zero. COMET RMSE was worse by 2.33 mL, and the negative bias indicates underprediction on average. The strong regularization produces a restrained population-level decline prior rather than proof of accurate individualized progression.

!Clinical transport replay

Scientific PDF, all patient/visit predictions and paired comparisons.

The COMET nominal follow-up groups also differ. At four months, MAE was 141.94 versus 166.48 mL for persistence; at eight months, 202.24 versus 192.31 mL; at twelve months, 225.17 versus 226.78 mL. Selected-model biases were −8.40, −91.68 and −134.67 mL respectively. The groups contain 71, 65 and 59 observed patients and therefore do not represent a complete balanced trajectory panel. These descriptive subgroup results were not used to alter the model. Nominal-visit metrics.

## Training-support description

The checkpoint includes a reference fitted only to the 65 OSIC baseline feature vectors. It reports ranges and nearest-neighbor distances; it does not output a calibrated failure probability or establish clinical eligibility. Four reused OSIC validation patients and 19 COMET patients exceeded the training reference. Their descriptive MAEs were higher than those within the reference, but these small, post hoc groups do not validate an abstention rule. Support assessments.

`training_support.json` is a newly added baseline-only sidecar. Its receipt pins the support and source hashes while retaining the original pre-COMET selector's model/config hashes unchanged.

## Implementation and checks

- [Model](../src/lungct/clinical_transport.py): `ClinicalTransportModel.fit`, `load`, `slopes` and `predict`; inference reads only the five baseline features and requested elapsed times.
- [Training](../scripts/train_clinical_transport.py) and [configuration](../configs/clinical_transport.json): existing run paths refuse overwrite; use fresh output/checkpoint paths to repeat.
- Selected model, summary and execution ordering, report/plot generator.
- [Tests](../tests/test_clinical_transport.py): 21 passed, covering harmonization, baseline clocks, exact anchoring, patient weighting, robust outliers, target/text/ID isolation, fitted-scaler immutability, state tampering and split guards. Scoped lint passed.
- Independent artifact audit: 16 checks passed, including all 60 fold scalers, selector ordering/identity, source hashes and exact saved-model replay on all 167 fitting/validation/transport patients.

No old test or calibration outcomes were used, and no pretrained weights were updated. These results do not establish CT-based COPD diagnosis, calibrated prognostic intervals, population screening or treatment guidance.
