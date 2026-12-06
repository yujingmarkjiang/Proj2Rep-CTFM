# Independent evaluation of CT information for FVC monitoring

Version 1 candidate protocol, 15 November 2026. **Draft: no external outcome analysis has been performed, and this is not a registered or clinically approved protocol.** The user reports an available deidentified cohort; its location, diagnosis mix, size and permissions have not yet been supplied. Its statistics remain unknown until inventoried. The [configuration](../configs/external_validation_protocol_v1.json) records unresolved choices explicitly rather than supplying invented cohort counts or clinical margins.

## Question, population and intended use

Among adults with confirmed idiopathic pulmonary fibrosis (IPF) in routine follow-up, does a baseline chest CT improve a 26-week measured-FVC forecast beyond the same baseline clinical information and two subsequently available PFTs? The intended research use is clinician review of functional trajectories. The study does not test treatment selection, mortality prediction, COPD screening or whether ordering another CT improves care. Broader fibrotic ILD is a separately described transport population, not pooled into the primary IPF result without a new prespecified definition.

Primary eligibility must be established at the monitoring landmark: adult, confirmed IPF known by then, alive with native lungs, eligible baseline CT and PFT, and the first two distinct quality-accepted follow-up PFTs available. Do not require a future visit or complete trajectory to enter the forecast denominator. Include all consecutively eligible patients from the specified sites and calendar period; do not select according to later FVC decline or model performance. The custodian must define the source sampling frame, diagnostic adjudication, quality rules and exclusions before the final lock.

## Data and cohort definitions

The [data dictionary](EXTERNAL_COHORT_DATA_DICTIONARY.md) defines source tables and Table 1 statistics, with empty intake templates. The [local census](DATA_AND_COHORT_STATISTICS.md) distinguishes acquired sources, unique people, CT files, visits, processed datasets and prior development exposure. Registry enrollment, downloaded slices and training records are not interchangeable sample sizes. Copies and expanded datasets do not add independent participants.

Maintain one stable pseudonymous patient identifier and a site identifier. All scans, reconstructions and PFTs for the same person remain linked. Retain an authorized custodian-held identity crosswalk to check OSIC, COMET and previous project exposure; a new identifier does not prove independence. A source-volume checksum detects identical inputs, not all reconstructions of the same patient. Record known and unknown encoder-pretraining overlap separately. No patient names, medical-record numbers or unshifted identifiers belong in reports or repository examples.

At minimum, source data comprise baseline demographics and diagnosis, CT acquisition/availability and geometry, measured PFT values with units/quality/reference equation, and dated treatments, events and follow-up. Preserve original FVC mL or liters and convert liters explicitly by 1,000. Do not reconstruct measured mL from rounded percent predicted. Keep model inputs separate from audit-only variables such as ethnicity, treatment, site and acquisition parameters. Preserve missing and unknown values; do not invent categorical values to satisfy the current model.

Future FVC, death/transplant, later treatment and loss-to-follow-up information must remain sealed from prediction. A custodian creates an assessment snapshot containing baseline and exactly the two available PFT updates, not a full patient record with future columns hidden by convention. Availability dates matter when results are reported after their measurement dates. The staging CSVs are a collection specification; they do not automatically implement a validated clinical-to-snapshot mapping.

## Time origin and outcome

Set baseline CT acquisition to relative day zero. Preserve the original baseline PFT day and the day its result became available. Initial assessment is when both the CT and baseline PFT are available. The monitoring landmark is when the second distinct post-initial-assessment PFT becomes available. Require the custodian to attest that these are the first two eligible updates and that all inputs were actually available then. Do not reset the baseline when a new PFT arrives.

The candidate primary horizon is **182 days after that landmark**. Predict at that nominal time before learning the future visit date. Select one observed quality-accepted FVC nearest the nominal time within **28 days**, resolving ties to the earlier measurement. Report its offset from the nominal date; the error includes this timing discrepancy. A 42-day window is a prespecified sensitivity. Do not recompute a prediction at a favorable observed future visit or use that visit as an update.

The candidate maximum baseline CT/PFT acquisition gap is 90 days. The nominal prediction must be no later than 364 days after initial assessment, matching the current model's original 52-week support check. This eligibility condition uses only landmark information. An observed outcome within the tolerance window can fall beyond that nominal support boundary; disclose this rather than retroactively changing forecast eligibility. Timing, acceptable CT acquisitions and spirometry standards must be clinically justified against aggregate external metadata before lock. These are draft design choices, not universal clinical standards.

## Frozen arms and fair comparison

| Role | Existing checkpoint | Same two PFT updates |
| --- | --- | --- |
| Primary CT arm | `regularized_fusion_v2/qwen_nv_glint_cv` | `sequential_monitor_v1` and `dynamic_blend_v1` |
| Primary CT-free reference | `regularized_fusion_v2/qwen_text_cv` | Same covariance and blend weights |
| Clinical-only secondary | `regularized_fusion_v2/clinical_reference_alpha1` | Same covariance and blend weights |
| CT without language secondary | `regularized_fusion_v2/nv_glint_cv` | Same covariance and blend weights |
| Conservative training-CV secondary | `regularized_fusion_v2/selected_cv` | Same covariance and blend weights |
| Most-recent FVC | Last available follow-up measurement | Identical information cutoff |

Paths are relative to `checkpoints/`. All baseline clinical transformations, PCA, kernel fits, Gaussian nuisance parameters and blend weights remain trained on development data. Original Qwen3-1.7B embeds the same baseline clinical snapshot in both primary arms; it does not receive future reports or outcomes. NV and GLINT supply frozen CT features. The two explicit primary families used the same development cohort and search framework; their family-specific kernel scales were separately selected during development. The upstream encoders were not fine-tuned on this external cohort.

Load the explicit text-only checkpoint: removing CT arrays from the full checkpoint triggers a clinical-only fallback and does not isolate CT. Missing or incompatible inputs are reported as prediction failures, never silent primary-arm fallback. Report both the common-success paired subset and the proportion/characteristics of all landmark-eligible patients who could not be predicted. Broader-input models, quantitative CT, recalibration or local fine-tuning would require separate development and a further untouched evaluation sample.

## Primary and secondary analyses

Primary effect: patient mean `absolute error(CT + text + clinical) - absolute error(text + clinical)` in mL; negative favors CT. Each patient contributes once. Report both MAEs, paired difference and uncertainty. The executable scaffold resamples patients within fixed sites with 5,000 seeded bootstrap draws and reports site-specific effects. This estimates the observed site mixture and cannot establish generalization to unseen sites; with few or small sites, uncertainty can be unstable. Final site inference must match the available number and sampling of hospitals.

Secondary descriptive analyses include RMSE, signed prediction bias, continuous calibration, the clinical and most-recent-FVC comparisons, timing-window sensitivity, acquisition/support strata and predefined age/sex/severity/diagnosis groups with sample sizes and uncertainty. Subgroup tests and factorial contrasts are exploratory unless multiplicity is addressed. Do not search external horizons, subgroups, encoders or clinical cutoffs for a positive result. The current minimal evaluator supplies MAE/RMSE/bias, site summaries and paired uncertainty; full calibration and missingness sensitivity must be finalized before confirmatory execution. The blend supplies point forecasts only; Gaussian-component bands are not blend predictive intervals.

The primary continuous accuracy estimand is conditional on observed in-window FVC among forecast patients alive with native lungs at the nominal target. Every forecast must have an outcome/status row. Death, transplant, missing PFT and unknown vital/transplant status have separate counts; null event dates do not mean confirmed survival. Do not assign an artificial FVC after a terminal event or silently delete missing patients. A complete-case estimate may be biased by informative follow-up. Collect missingness reasons and baseline predictors of observation; prespecify justified inverse-observation weighting and departures from missing-at-random assumptions before final execution. Treatment changes remain part of observed care and are not evidence of a causal treatment benefit.

A clinician-approved useful-improvement or equivalence margin is **not yet defined**. A confidence interval containing zero is not evidence of no CT value. A precise null finding requires an independently justified margin and adequate precision; numerical MAE improvement alone does not establish clinical utility. The [precision plan](EXTERNAL_VALIDATION_PRECISION.md) uses only training-derived variability with effect assumptions, variance inflation, site and attrition sensitivity. It does not supply a journal-mandated sample size. A downstream clinical workflow/utility study needs a concrete review decision and separate protocol.

## Executable separation and lock

`scripts/external_validation.py` implements four stages:

1. `freeze` hashes the candidate configuration, this protocol, model state/support, source code, preprocessing, feature-bank identities, original weights/tokenizer/config assets and environment lock. The receipt labels its draft status. It is an integrity record, not proof of public preregistration or absence of prior outcome access.
2. `audit-inputs` accepts only structured pre-landmark snapshots, checks clocks, units, adult/IPF status, two updates, horizon, exact exposed identifiers and duplicate CT hashes. It reads zero future FVC values. A separate custodian flow table must cover the full source population and all excluded/failed patients; snapshot counts alone are not cohort eligibility counts.
3. `predict` verifies frozen inputs and feature provenance, runs all named arms on the same histories and writes predictions plus a SHA receipt before accepting any outcome input. Real external execution requires a finalized locked configuration and cohort provenance attestations. A clearly marked synthetic engineering mode exists for software verification only.
4. `evaluate` verifies prediction, input, feature and artifact hashes before opening sealed outcomes. It requires a status row for every forecast and reports the conditional endpoint and flow. It cannot manufacture external data, clinical validity or a complete confirmatory statistical analysis from a receipt.

Example metadata-only intake:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/external_validation.py audit-inputs \
  --snapshots /authorized/cohort/assessment_snapshots.jsonl \
  --output /authorized/cohort/pre_outcome_input_audit.json
```

The snapshot schema is documented in the data dictionary. Relative-day shifts must preserve within-patient intervals. Feature manifests must bind the same pseudonymous patient, source CT volume hash, exact encoder revisions, feature shape/checksum and original baseline-prompt hash. GPU extraction remains preferred; cached frozen representations permit exact CPU follow-up inference without rerunning billion-parameter encoders.

## Current deliverable and remaining clinical work

Candidate identities, intake rules, a cohort-statistics specification, precision scenarios and an outcome-separated engineering workflow are reviewable now. The user-reported external cohort has not yet been located. No external patient count, performance, clinical benefit or publication readiness is asserted. Finalize the sampling frame, quality/timing criteria, analysis of missingness, calibration/site inference and clinical margins before external outcomes are exposed, then generate a new final lock. Existing exposed OSIC/COMET material remains development evidence.

Reporting follows [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378); risk-of-bias review should use [PROBAST+AI](https://www.bmj.com/content/388/bmj-2024-082505). The independent readiness review explains the remaining evidence gaps and journal-fit limits. If the user cohort is unsuitable, [verified access alternatives](EXTERNAL_COHORT_FEASIBILITY.md) document PFF, AILDR and IPF-PRO without treating their enrollment totals as our usable sample.
