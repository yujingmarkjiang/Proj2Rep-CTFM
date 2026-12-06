# Additional fibrosis data: acquired records and access routes

Checked 14 November 2026 against primary repositories and study-owner documentation. The useful immediate addition is **73 COMET-IPF clinical trajectories with 195 observed future FVC measurements**. These GEO records contain no CT files; they expand the clinical-only path. Larger cohorts with paired HRCT and physiology require a research-access process.

## Acquired now

| Source | What is actually released and validated | Use and limits |
| --- | --- | --- |
| [GSE132607, COMET-IPF](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132607) | 276 sample-metadata rows, 75 source identifier strings, 74 baseline samples; 73 usable baseline-plus-follow-up patient identifiers and 195 future FVC targets | Clinical-only FVC monitoring. Nominal baseline/4/8/12-month visits; age, sex, ever-smoking, raw FVC and FVC% predicted, plus DLCO where present. No CT is supplied by this release. |
| [GSE93606, Royal Brompton/Imperial](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93606) | 174 transcriptome samples representing 57 IPF patients and 20 controls; 57 baseline FVC% and 56 baseline DLCO% values | Baseline clinical auxiliary resource only. All released follow-up FVC entries are missing. Do not call repeated blood samples repeated PFT measurements. |

Only the official brief SOFT metadata exports were acquired, approximately 1.89 MB, plus the small [COMET registry protocol](https://clinicaltrials.gov/study/NCT01071707). Raw gene-expression arrays were not needed. The public source files, hashes and parsed clinical records are retained in the download receipt and clinical validation manifest.

The originating COMET protocol explicitly specifies FVC in liters in its primary outcome. The [original COMET methods publication](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2014.00056/full) reports the same unit. Raw `fvc_raw` is retained and converted by multiplication by 1000; FVC% predicted is a separate field. No predicted-percent value is converted to mL. The source labels visits in nominal months, so weeks are explicitly approximated as months × 52/12. Clinical baseline is week zero; no CT acquisition time is fabricated.

COMET source ID44 lacks baseline FVC and is excluded from this baseline forecast set. ID65 has no released baseline visit and an implausible recorded age of 113.7, and is excluded. Two otherwise eligible future visits lack FVC and remain missing. One recorded baseline age of 81.1 exceeds the nominal study eligibility limit but is physiologically plausible; that patient is retained with a source-quality flag. No patient IDs are silently merged or repaired to reproduce the paper's stated cohort size.

The smoking field is **ever smoking**, not current versus former smoking. Positive answers therefore retain unknown former/current components. The expanded numeric input represents those components with missing indicators rather than pretending every ever-smoker is an ex-smoker.

GSE93606's series description defines composite-event codes as 1/2, but its released IPF baseline metadata uses 0/1. Those raw codes and follow-up durations are preserved for investigation, but no inferred composite-event training label is issued. Its repeated transcriptome samples do not increase the count of people or create released future FVC outcomes.

The two GEO series describe different US COMET and UK Royal Brompton cohorts, but globally linkable identities are unavailable. Absence of overlap with each other or with OSIC cannot be guaranteed from different identifier schemes. Other papers reusing COMET do not supply additional independent patients automatically.

## Data incorporated into the exploratory fitting cohort

The new [input module](../src/lungct/expanded_inputs.py) preserves the existing 32-dimensional normalization state and rebuilds target-free prompts. New COMET prompts describe a clinical study baseline and missing CT; future FVC/DLCO and progression flags remain outside the prompt.

The first expansion has 391 fitting patients: 65 existing OSIC + 73 COMET fibrosis patients and 253 existing NHANES obstruction patients. A separate version adds 179 validated TCGA post-bronchodilator-label patients from the lung-cancer source, producing **570 fitting patients: 138 fibrosis and 432 obstruction**. The original 262 validation patients are unchanged; original calibration, stress and test records were not read or reassigned. All new-source candidates are used for exploratory fitting under the user's stated preference, so there is no independent COMET or TCGA test claim. TCGA absolute pre-BD volumes are missing and are not fabricated.

Receipts: COMET-only expansion, COMET + TCGA expansion. Rebuild with [the preparation script](../scripts/prepare_expanded_training.py). Seventeen focused tests verify units, nominal timing, identity/missingness handling, strict pre-outcome input construction, and unchanged original validation records.

## Larger paired-imaging cohorts

| Cohort | Verified scale/content | Current access route and practical value |
| --- | --- | --- |
| [AIIB23](https://codalab.lisn.upsaclay.fr/competitions/13238) | 172 OSIC-source fibrosis scans released to approved challenge participants: 120 training and 52 validation for airway segmentation; the primary paper specifies 95 training cases for mortality TaskII at 63 weeks | Requires signed registration form, institutional email and CodaLab registration; download links are emailed after approval. Can add airway and mortality supervision. OSIC provenance means overlap with our Kaggle data must be checked by identifiers or image hashes; neither independence nor complete duplication is established. Test scans are not publicly released. |
| [MedGIFT/HUG ILD database](https://medgift.hevs.ch/wordpress/databases/ild-database/) | 128 patients, 108 HRCT image series, 13 histological ILD diagnoses, 99 clinical parameters and 3D pathology-pattern regions | Signed end-user agreement and research request to the custodian. Relevant CT-pattern/diagnosis supervision; serial FVC availability has not been verified from released files. |
| [LTRC via BioLINCC](https://biolincc.nhlbi.nih.gov/studies/ltrc/) | 4,486 participants, including 1,130 ILD and 1,403 COPD subjects; CT, physiology, exposure/symptom information and surgical pathology | Registered investigator request and approved study. Particularly useful for a common ILD/COPD imaging-physiology model. Surgical sampling limits representativeness; cohort size does not imply every participant has complete paired CT and serial PFTs. |
| [AILDR](https://www.sydney.edu.au/medicine-health/our-research/research-centres/aildr.html) | More than 4,000 participants across 23 Australia/New Zealand sites, annual clinical follow-up and a serial HRCT repository | Multisite Steering Committee approval, study proposal/field list, then ethics approval and protocol. Strong candidate for longitudinal external evaluation once access is approved. |
| [Australian IPF Registry](https://www.sydney.edu.au/medicine-health/our-research/research-centres/aildr.html) | Finalized registry of 867 participants; longitudinal PFTs, routinely collected HRCT, patient-reported outcomes, and continuing vital/transplant-status updates where possible | Research-access application through the registry. AIPFR also supplied AIIB's nonpublic test-fibrosis group, so dataset aliases need an overlap audit. |
| [PFF Patient Registry research data](https://www.pulmonaryfibrosis.org/get-involved/pff-community-registry/current-research) | Deidentified longitudinal clinical information, biosamples and HRCT from thousands of participants | Ancillary-study proposal and scientific review; investigators without a PFF Care Center partner can apply with a fee. The current community-survey registry and the former imaging-rich patient registry are different resources. |
| [OSIC Cloud](https://osicild.org/cloud/) | Curated multinational ILD imaging, clinical information and longitudinal follow-up beyond the small Kaggle release | Member-institution access; registration alone is insufficient without the institutional relationship. Larger OSIC sources must be deduplicated against existing OSIC-derived development/pretraining sets. |

The [AIIB primary dataset paper](https://arxiv.org/pdf/2312.13752) distinguishes public-to-approved-participant OSIC-source scans from its held-out AIPFR/COVID-19 test sources. The site's current registration instructions were inspected directly; a local access-note receipt records the route. No emails, forms, institutional claims or accounts were submitted by this work.

The machine-readable source catalog distinguishes acquired metadata, usable training records, request-only sources and overlap limitations. Additional lung CT alone is not automatically a fibrosis-progression label: RIDER/NLST engineering scans and weak report-derived findings must retain their own endpoint definitions.
