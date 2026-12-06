# External fibrosis cohort definition and statistics

This specification defines what to collect and report; it does not assert that an external cohort has been supplied or that every requested variable exists. The current protocol is a draft for adults with established IPF, a baseline chest CT and baseline PFT, and two available post-baseline PFTs. Other fibrotic ILD is a separately described transport population. Follow [the authoritative draft protocol configuration](../configs/external_validation_protocol_v1.json) and the scientific review.

The machine-readable dictionary defines 118 fields across nine relational tables. Empty CSV headers are in the intake template directory. These are collection and mapping templates, not a claim that the strict snapshot/evaluator CLI automatically ingests every CSV. The CLI's JSON schemas deliberately allow fewer fields. The custodian should retain the complete collection tables and produce outcome-free prediction snapshots plus a separate sealed outcome export.

## Tables, keys and access phases

| Table / empty template | Row unit and required linkage | When usable |
|---|---|---|
| cohorts.csv | One source cohort; `cohort_id` unique | Source, access and exposure audit before prediction |
| sites.csv | One clinical site within a source cohort | Site inventory and baseline description |
| participants.csv | One pseudonymous participant; globally unique `patient_id` | Pre-landmark eligibility and clinical characteristics |
| ct_series.csv | One CT series/reconstruction; group reconstructions by `study_group_id` | Image acquisition, quality and overlap audit; no future report |
| pft_prelandmark.csv | One available pre-landmark spirometry session; unique `pft_id` | Baseline/history inputs and input-selection audit |
| assessments.csv | One primary monitoring landmark per participant | Snapshot selection, target-time derivation and prediction coverage |
| pft_outcomes_sealed.csv | One follow-up spirometry session; link to participant | Sealed until predictions, model and analysis are frozen |
| followup_status_sealed.csv | One status row for **every** predicted participant | Death, transplant, contact, missingness and endpoint selection after freeze |
| events_sealed.csv | One intercurrent event; zero or more rows per participant | Post-landmark admissions, exacerbations and treatment changes after freeze |

Use pseudonymous IDs and relative dates only. The selected baseline CT acquisition is day zero for each participant; retain the same origin across all tables. Negative days are permitted for a baseline PFT before CT. Keep acquisition and availability separate: an observation cannot enter a forecast before its result or image is available. Do not export names, addresses, birth dates, raw clinical notes, raw DICOM UIDs or crosswalks containing direct identifiers. A source hash helps detect exact reuse but does not prove independence; a custodian identity crosswalk is needed when participants are recoded or scans reconstructed differently.

The dictionary marks fields `model_required`, `required`, `recommended`, `optional` or `derived`. Model-required fields describe the current model's input contract, not a request to invent missing values. FVC percent predicted is required for the baseline record; it is desirable but unnecessary for the two FVC updates. Preserve unknown categories and unavailable measurements in the collection tables. The strict model can abstain or exclude an unsupported input; record that failure in the full denominator. An empty CSV contains no participant or outcome data.

## Eligibility and time rules

1. Verify the source diagnosis, adult status, native-lung status and independent-patient eligibility using information available by the monitoring landmark. Preserve the screened source population, all exclusions and unresolved cases. Do not require a future FVC to enter the landmark-eligible denominator.
2. Select baseline CT/PFT using a rule fixed before outcomes are seen. The current candidate CT/PFT acquisition gap is at most 90 days; it is a feasibility proposal needing clinical review. The original assessment is `max(CT.available_day, baseline_PFT.available_day)`.
3. Supply all available pre-landmark PFT sessions to the custodian selection audit, including unselected sessions and quality failures. Select the first two distinct, accepted post-original-assessment sessions by the prespecified availability rule. Resolve date/reporting ties deterministically. Their values, test days and availability days must be known at the monitoring assessment. Exactly two enter the current model; an attestation is needed that an earlier eligible session was not selectively omitted.
4. The monitoring assessment is when the second selected PFT becomes available. The frozen nominal target is `assessment_day + 182`, which must be no later than `initial_assessment_day + 364`. This restriction is decidable before any future outcome. It is not measured from the baseline PFT date.
5. After prediction freeze, select the acceptable outcome nearest the nominal target within 28 days; ties select the earlier day. Repeat the separately labelled sensitivity analysis with a 42-day window. Keep the forecast at its original nominal date. Report actual outcome lags and outcomes observed beyond the nominal support boundary, without retroactively altering eligibility. Do not interpolate between future outcomes or rerun a nominal forecast at the selected outcome date.
6. Ascertain death, transplant and last contact for all predicted participants. Null event dates do not distinguish a confirmed absence from an unknown event status; preserve that distinction in the status table. The primary continuous-outcome accuracy population is observed in-window FVC among people alive with native lungs at the nominal target. Report every terminal event and absent outcome from the original landmark denominator. A transplant cannot contribute a post-transplant native-lung FVC.

Medication, oxygen, comorbidity, FEV1 and DLCO fields support cohort characterization and sensitivity planning. They are not automatically added model predictors. Baseline treatment is observed care; post-landmark therapy changes remain sealed during prediction. The study does not estimate comparative treatment benefit.

## Mapping to the strict executable snapshots

The prediction input is JSON Lines, one object per eligible patient. Its top-level fields are exactly `patient_id`, `cohort_id`, `site_id`, `diagnosis`, `diagnosis_available_day`, `alive_with_native_lungs_at_assessment`, `baseline`, `ct`, `history`, `assessment_day` and `feature_manifest`. Baseline fields are `pft_day`, `available_day`, `fvc_ml`, `fvc_percent_predicted`, `age_years`, `sex` and `smoking_status`. CT fields are `acquisition_day`, `available_day`, `quality_accepted` and `source_volume_sha256`. Each of exactly two history objects contains `day`, `available_day` and `fvc_ml`. Other fields, including free text and future measurements, are rejected.

Map `baseline.sex` from `participants.sex_for_reference_equation`; map baseline PFT values/dates from the accepted baseline session. `alive_with_native_lungs_at_assessment` is a verified pre-landmark attestation, not derived from a future absence of events. Quality, diagnostic confirmation and first-two-history selection are verified in the custodian's full tables; the minimal snapshot cannot independently prove those attestations. The feature manifest must identify the same patient, selected source-volume hash, exact image/text encoder revisions, feature checksums/dimensions and baseline-prompt hash.

The evaluator's sealed JSON Lines file requires exactly `patient_id`, `measurements`, `death_day`, `transplant_day`, `last_contact_day`, `missing_reason`, `vital_status_at_target` and `lung_status_at_target`. Each measurement has `day` and `fvc_ml`. Map the collection field `death_status_at_nominal_target` to `vital_status_at_target` with values `alive`, `dead` or `unknown`; map `transplant_status_at_nominal_target` to `lung_status_at_target` with values `native`, `transplanted` or `unknown`. Keep one outcome/status object for every successful forecast, even with an empty measurement list. Known missing dates use JSON `null`; that alone is insufficient to establish a known status. Do not pass the broad staging CSV field names as unexpected extra JSON keys.

## Table 1 and cohort flow

Construct baseline Table 1 only from pre-landmark data, before examining future FVC values. Describe each development source separately, each proposed external cohort separately, and external IPF versus other-ILD transport populations separately. Show sites within the external study when privacy and size permit. Avoid significance tests that imply baseline populations must be statistically identical.

| Domain | Prespecified quantities | Denominator and missingness |
|---|---|---|
| Source and setting | Cohort, country/region, recruitment years, care setting, sampling frame, sites | All screened source participants; distinguish unavailable metadata from zero |
| Participant flow | Source records, unique people, diagnosis-eligible adults, baseline CT/PFT eligible, two-PFT landmark eligible, complete supported inputs, forecasts produced | Unique people at every stage; mutually exclusive primary exclusion reason plus retained secondary flags |
| Diagnosis and severity | Confirmed IPF/other subtype, diagnostic ascertainment; baseline FVC mL and percent predicted; optional DLCO/FEV1/oxygen | Report observed and missing counts; declare severity bands before external results |
| Demographics and exposure | Age, recorded sex variable, smoking and pack-years; authorized race/ethnicity and gender data if available | Continuous mean/SD and median/IQR; categorical count/percent; explicit unknown/unsupported categories |
| Observed care | Baseline antifibrotic/other prespecified therapy, oxygen, major comorbidity groups | Known by landmark; no later therapy used to redefine baseline |
| Timing | CT-to-baseline-PFT gap, acquisition-to-availability lags, initial-to-monitoring assessment interval, the two history intervals | Median/IQR and range; preserve negative CT/PFT gaps and show absolute-gap distribution |
| CT acquisition | Unique exams versus series/reconstructions, vendor/model, kernel, contrast, phase, thickness, spacing and slice count | Count images separately from people; quality failures and unsupported acquisition reasons |
| PFT validity | Quality grades, accepted sessions, replicate rules, reference equations and bronchodilator status | Count sessions separately from maneuvers; no visits treated as independent patients |
| Input availability and coverage | Each required feature present, missing clinical fields, unsupported categories, CT extraction failures, all-arm prediction coverage | All landmark-eligible participants, with counts by site and arm |
| Independence and provenance | Exact ID/series/volume duplicates, custodian crosswalk, known/project/foundation exposure, unresolved overlap | Audit ledger; do not publish private crosswalks or call unresolved exposure absent |

After the final model and predictions are locked, report a separate outcome/follow-up table: evaluable primary and sensitivity endpoints, actual visit lags, follow-up/contact duration, death, transplant, unable-to-perform PFT, quality rejection, loss to follow-up and other missingness, treatment changes and admissions. Compare pre-landmark characteristics of evaluated versus missing/failed cases descriptively. Do not reveal those outcome-dependent groups or counts during model selection. Report count denominators explicitly, including unknown survival/transplant status.

For every continuous variable report units and its nonmissing sample size. For every categorical variable report counts, denominator and missingness; do not silently normalize percentages to nonmissing cases. Use one patient contribution per primary forecast. Multiple image banks, repeated scans, repeated visits and overlapping releases do not create additional independent participants. Never sum a subset into its parent as if disjoint. Suppress small identifying cells where required while retaining a complete private audit.

## Validation checks and reporting limits

Check referential integrity, unique session and assessment keys, exact duplicate source volumes, chronology, positive finite physiological measurements, unit conversion and reference-equation changes. Outlier flags require review; do not clip values or drop deterioration using the eventual FVC error. Resolve same-day replicate sessions using a frozen quality rule, not whichever value improves the prediction. Retain exclusion and processing receipts without future values in the prediction log.

Data completeness is a measured characteristic, not an assumption. If required diagnosis, permissions, participant crosswalks, PFT quality or terminal-event ascertainment cannot be established, state that gap and narrow the supported claim. The collection templates do not confer access authorization or establish a completed validation. The model/analysis lock, fixed-site bootstrap and missingness sensitivity plan serve distinct purposes; none establishes transport to unobserved hospitals or clinical utility by itself.
