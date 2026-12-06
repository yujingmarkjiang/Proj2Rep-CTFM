# Cohort-wide evaluation and a bounded forecast refinement

Version 2 extends the draft external study without changing its primary model,
CT-free reference, time origin or outcome definition. It adds source-population
accounting, partial-input failures, continuous calibration diagnostics and
missing-FVC sensitivity. A separate training-only model experiment checks a
time-aware update correction. No user cohort has been located or evaluated.

The version 1 code, assets, results and 368-file candidate lock remain unchanged.
The [version 2 configuration](../configs/external_validation_protocol_v2.json)
and new `scripts/external_validation_v2.py` have separate identities. Both
protocols remain drafts until cohort feasibility, clinical criteria and the
complete analysis are finalized before external outcome access.

## Every eligible person remains visible

Provide an outcome-free `source_flow.jsonl` with one record per screened person.
The empty template and schema define:

| Field | Meaning |
| --- | --- |
| `patient_id`, `cohort_id`, `site_id` | Stable pseudonymous linkage; all visits/reconstructions grouped |
| `landmark_eligible` | Custodian-adjudicated eligibility known at the landmark |
| `assessment_day` | Relative day of the second-PFT availability landmark; required if eligible |
| `exclusion_reason` | Pre-outcome reason for every noneligible person; null if eligible |
| `snapshot_unavailable_reason` | Reason an eligible person has no model-compatible snapshot; otherwise null |

Keep the full nine-table clinical collection from the [data dictionary](EXTERNAL_COHORT_DATA_DICTIONARY.md).
The flow ledger attests clinical eligibility; software cannot independently
verify diagnosis, consecutive recruitment, first-two-PFT selection or permissions.
Future attendance never defines eligibility. Confirmed clinical eligibility and
model-compatible inputs are different denominators. Missing percent-predicted
FVC, unsupported demographic coding or unavailable baseline input can prevent
a model-compatible snapshot without removing the person from source coverage.

The audit verifies that every eligible person has a valid snapshot or an
explicit unavailability reason. It rejects duplicate IDs, changed clocks,
future-outcome fields, known exposed eligible identifiers and contradictory
metadata. All eligible IDs are checked, including those without snapshots.
An exact-ID check cannot detect independently recoded participants; the
custodian's overlap crosswalk remains essential.

## Partial imaging or text failure does not erase clinical coverage

The predictor loads each required frozen bank independently. A missing
manifest, missing array, absent bank, invalid shape or nonfinite vector is
reported for the affected arms. Clinical-only and latest-FVC arms can still
run when their own inputs are complete. No CT arm silently uses its clinical
fallback. The output retains an availability code for every arm and reports
successful predictions divided by **all landmark-eligible people**.

Each forecast also retains the original baseline training-reference support
assessment. It describes distances/ranges in the fitting data, not a calibrated
failure probability. These flags do not exclude external patients or change
predictions. A pre-outcome prediction-separation ceiling is saved before any
future FVC is opened; a later observed-outcome subset has its own ceiling.

Identity, CT-source, encoder-revision or checksum mismatches refuse the run;
these are not ordinary missing-modality observations. Unexpected software or
model errors also refuse a completed result. Fix and document their causes
before proceeding; the workflow does not silently discard exceptions. Missing
source snapshots have pre-outcome reasons in the flow ledger and remain in
coverage even though no numerical prediction is fabricated.

All comparison arms still use their original frozen checkpoints and exactly
the same two PFT updates and nominal 182-day horizon. Required CT/text feature
arrays bind the original baseline prompt and source-volume hash. GPU extraction
is preferred; cached vectors permit efficient downstream CPU prediction.

## Paired comparisons and full-cohort outcomes

Seal predictions and their SHA receipt before opening an outcome file. The
evaluator rechecks code/model/config, source flow, snapshots, cohort metadata,
feature manifests and arrays first. Every landmark-eligible person then needs
exactly one outcome/status row, **including people whose models could not run**.
Deaths, transplantation, unknown status and missing in-window FVC appear in
the all-eligible outcome flow.

The primary CT increment uses the subset with both CT+text and text-only
forecasts. Both primary arms use identical observed outcomes and one vote per
patient. Calibration for the primary arms uses that same paired panel, avoiding
different case mixes. Prespecified secondary contrasts have their own explicit
paired denominators. Report coverage alongside accuracy: conditional accuracy
among successful model inputs is not workflow-wide accuracy.

The nominal 26-week prediction, nearest outcome within 28 days, earlier tie,
and 42-day window sensitivity are unchanged. Outcome timing does not rerun the
forecast. Death/transplant categories are mutually exclusive flow categories,
not incidence counts; death takes precedence if both apply. Known contradictory
event dates/status or pre-landmark terminal events are rejected.

## Calibration and missing-outcome sensitivity

[Continuous calibration diagnostics](FVC_CALIBRATION.md) report mean prediction
bias, an observed-on-predicted OLS intercept/slope, fixed-bin residuals and
site-specific summaries. Patient bootstraps preserve the observed site mixture;
they do not measure transport to new hospitals. Nonidentifiable slopes and
unsupported intervals are omitted explicitly. The 20-person interval guard
is an engineering choice, not evidence of adequate clinical precision. No
external outcome is used to recalibrate or change a forecast.

[Missing-FVC sensitivity](FVC_MISSINGNESS_SENSITIVITY.md) uses the identity
`-|a-b| <= |a-y|-|b-y| <= |a-b|` for each patient's two fixed forecasts.
It bounds the mean paired error among all confirmed-alive/native paired
forecasts even when some FVC values are missing. A fixed signed-fraction grid
shows which missing-patient differences would change the mean's sign. These
are algebraic bounds, not confidence intervals or imputed FVC values. They do
not assume missing-at-random, define FVC after death/transplant, repair unknown
target status, or establish clinically useful equivalence.

The prediction-separation ceiling is also informative before outcomes: almost
identical CT and reference predictions cannot yield an arbitrarily large mean
paired MAE difference in the same panel. This diagnoses limited model contrast;
it does not establish that CT itself lacks clinical information.

## A real training-only refinement check

The separate [monitor refinement study](MONITOR_REFINEMENT_V2.md) tests a
time-aware shrunk innovation correction. It refits static-prior preprocessing,
candidate selection, Gaussian nuisance and convex controls inside the relevant
patient folds, using only 65 training patients. The bounded GPU experiment
compares identical future targets after one and two updates. Historical
architecture choices remain development-informed; this is not external evidence.

The new correction loses to the stronger Gaussian/convex controls and remains
experimental. Its saved checkpoint is retained for reproducibility. The
external study's primary strategies are unchanged. Further candidate searches
on the same patients would not substitute for an independent cohort.

## Commands and reviewable output

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/external_validation_v2.py audit-inputs \
  --source-flow /authorized/cohort/source_flow.jsonl \
  --snapshots /authorized/cohort/assessment_snapshots.jsonl \
  --output /authorized/cohort/pre_outcome_audit_v2.json
```

The `freeze`, `predict` and `evaluate` stages have separate output paths and
refuse overwrites. Real prediction requires the finalized locked protocol and
cohort authorization/outcome-separation attestations. Synthetic engineering
mode requires the explicit `SYNTHETIC` cohort ID and remains marked in every
evaluation. The fixture exercises missing image/text inputs and absent snapshots;
its outcomes are artificial and are created only after the prediction receipt.

`scripts/report_external_validation_v2.py` generates a standalone PNG/PDF from
aggregate evaluated results, showing coverage, binned calibration, missing-FVC
sensitivity and paired contrasts. It reads no participant-level outcome file.
Its coverage CSV retains each arm's full eligible denominator.

The source cohort, calendar/site sampling, PFT/CT quality and timing, clinical
useful-effect margin, unknown-event ascertainment, final site inference and
clinical utility still require cohort-specific review. This extension improves
the executable research package; it does not make the project clinically
validated or ready for a particular journal.
