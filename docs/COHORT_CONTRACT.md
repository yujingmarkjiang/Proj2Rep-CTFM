# Clinical cohort intake

This is an intake specification, not a statement that these clinical data are already present. The downloaded RIDER/NLST datasets do not contain the comparative antifibrotic-treatment/FVC evidence required for the lead study.

Use pseudonymous patient IDs consistent across tables, visits and acquisitions. Keep linkage keys and identifiable records in the institution's approved environment. Shifted dates must retain within-patient intervals and treatment/imaging order. Do not fabricate dates or fill unavailable fields with zero.

## Baseline/decision table: one row per patient and defined decision

Required columns for inventory:

```text
patient_id,decision_id,site_id,cohort_role,diagnosis,diagnosis_reference,index_date,baseline_visit_id,ct_series_uid,ct_path,ct_date,pretreatment_confirmed,baseline_fvc_ml,baseline_fvc_percent_predicted,baseline_dlco_percent_predicted,treatment_arm,treatment_start_date,comparison_design,randomized,split,last_followup_date
```

- `cohort_role`: detection, prognosis, or treatment. A cohort's role must match available outcomes and sampling.
- `diagnosis_reference`: how the diagnosis was established and adjudicated; include an explicit control/mimic category for detection work.
- `index_date`: time of eligibility and the treatment decision/randomization, not a date chosen using future outcomes. Record time-of-day if scan and treatment occur on the same day.
- `ct_path`: local DICOM series directory or volume path. Retain original UIDs, manufacturer, reconstruction kernel, spacing, contrast, dose and breath phase in a linked acquisition table. Do not publish identifiable source paths.
- `pretreatment_confirmed`: true only after the CT and baseline clinical measurements are verified to precede the decision/treatment exposure as required by the protocol. A date comparison alone may not establish ordering on the same day.
- `comparison_design`: randomized, observational, or single_arm. Single-arm outcomes can support response/prognosis under treatment, not comparative benefit by themselves.
- `randomized`: verified from trial design and allocation records; never infer it from balanced groups.
- `split`: leave blank during intake. The protocol will assign development, tuning, calibration, external validation and prospective roles by patient/site/trial/time.

## Follow-up table

```text
patient_id,decision_id,visit_id,visit_date,fvc_ml,fvc_percent_predicted,dlco_percent_predicted,ct_series_uid,ct_path,quality_status,visit_reason
```

Keep all observed PFTs with exact intervals and quality information, not only a favorable post-treatment measurement. Record clinically indicated versus scheduled scans because observation times can depend on disease severity. Include missingness reasons in a linked table where available.

## Treatment and clinical events

```text
patient_id,decision_id,event_type,event_date,treatment_name,dose,reason,adjudication_reference
```

Include initiation, discontinuation, switching, relevant background treatments, exacerbations/adverse events, death and transplantation. Preserve censoring and last-contact dates. Do not encode death as a missing PFT with ordinary random missingness or invent an FVC after death.

## Inventory before modeling

Report independent patients and outcome information by diagnosis, drug/comparator, site, trial and date range. Count CT availability before treatment, repeated PFTs through the target horizon, deaths/transplants, attrition and overlapping patients across sources. Verify independent validation and foundation-pretraining membership. Compare missingness by arm and severity. Simulate precision/power before choosing a trainable model size.

Eligibility, time zero, treatment strategies and outcome handling must be specified before fitting a comparative-effect model. The schema does not itself establish causal identifiability, sufficient sample size or clinical readiness.
