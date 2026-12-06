# Local data and cohort statistics

Generated 2026-11-15T16:56:17.003242+00:00 by `scripts/summarize_cohorts.py`.

We have substantial CT and text data, but the current paired CT–serial-FVC development cohort remains OSIC. Files, visits, tasks and source-derived subsets are not independent patients. No globally deduplicated patient total is claimed.

| Source | Source people/keys | Records in stated scope | People with local CT | Serial-FVC people | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| OSIC | 176 | 1549 | 176 | 176 | 65 fitting / 29 repeatedly used development; historical partitions do not become fresh validation |
| COMET_IPF | 73 | 73 | 0 | 73 | all 73 used in exploratory expansion; no CT; nominal month timing |
| Imperial_GSE93606 | 77 | 77 | 0 | 0 | baseline only; ambiguous progression coding quarantined |
| NHANES | 657 | 23433 | 0 | 0 | BD-selected age 40–79 A/B-quality subgroup; 253 fit / 233 development / 171 historical temporal count only |
| TCGA_PFT | 1026 | 1026 | 3 | 0 | 179 clinical-only expansion patients; three-person CT pilot is a subset, not extra patients; CT–PFT timing unverified |
| CT_PET_ventilation | 20 | 20 | 3 | 0 | three patients with paired inspiration/expiration CT downloaded; no FVC, ratio, BD or adjudicated COPD labels |
| RIDER_LUNG_CT | 32 | 561 | 32 | 0 | technical acquisition/repeatability or longitudinal ingestion; not fibrosis monitoring validation |
| NLST | 50 | 144 | 50 | 0 | technical acquisition/repeatability or longitudinal ingestion; not fibrosis monitoring validation |
| NLST_public_clinical | 53452 | 53452 | 50 | 0 | full public clinical subset; the 50 downloaded CT people are included here; no released serial FVC in these tables |
| CT_RATE_partial | 2 | 2 | 2 | 0 | two corrected-v2 training volumes; full source cohort not acquired |
| RadGenome_text | 21303 | 2105802 | 0 | 0 | report/annotation rows only; overlaps CT-RATE provenance, no downloaded images for this text census |
| RadGenome_LLM_pilot | 2256 | 2256 | 0 | 0 | 2,256 source-derived text examples; test answers not opened; not additional independent clinical participants |

## OSIC roles and denominator reconciliation

The original clinical release contains 176 people and 1549 FVC rows. Conservative CT QA retained 147 people and excluded 29 from that image pipeline; original files remain present.

The downloaded package has 34,290 files, including 34,287 DICOM files: 33,026 train and 1,261 demonstration-test copies. There are 33,026 distinct DICOM SHA-256 values. Thus the old registry's 34,287 is a physical-file denominator, not independent slices or patients. The five demonstration patients overlap training.

| Current/historical role | People | Future targets used in current records | Interpretation |
| --- | ---: | ---: | --- |
| Current OSIC fitting | 65 | 451 | Development fitting |
| Reused OSIC development | 29 | 206 | Repeated selection; no independent-test claim |
| Historical calibration | 24 | Withheld | Previous role; file counted and hashed only |
| Original OSIC test | 29 | Withheld | Historically used; cannot relabel as fresh |
| Imaging-QA exclusions | 29 | Withheld | Clinical-only same-source stress group |

The original image-qualified fitting partition had 89 people before the calibration carve-out. The two-update monitoring subset has 321 fitting and 148 development future targets after two earlier observations; these remain correlated observations from the same people.

## Demographics and missingness

Numeric summaries use finite observed values; missing values have their own denominators. Quantiles use linear interpolation. Sex/smoking values retain source categories; ever-smoking is not converted to current/former smoking. DICOM ages and sex are descriptive deidentified fields, not adjudicated clinical demographics.

| Analysis group | n with age / missing | Age median (IQR), years | Baseline FVC median (IQR), mL |
| --- | ---: | --- | --- |
| OSIC fit | 65 / 0 | 69.0 (64.0–72.0) | 2869.0 (2315.0–3255.0) |
| OSIC reused development | 29 / 0 | 68.0 (63.0–72.0) | 2581.0 (2297.0–3660.0) |
| COMET already-used clinical cohort | 73 / 0 | 67.2 (61.8–72.4) | 2820.0 (2020.0–3310.0) |

The JSON contains source-specific age/sex/smoking distributions, missing predictor counts, visit counts/timing, observed outcome summaries for the used fitting/development sources, and technical imaging acquisition summaries. Historical holdout files were counted and hashed without loading their rows. NHANES demographic/label summaries cover the 486 fitting/development records only; the 171-record historical temporal group remains counts-only.

## Expanded model denominator

The expanded fitting file has 570 records: 65 OSIC, 253 NHANES, 73 COMET, 179 TCGA. These comprise 138 fibrosis records and 432 obstruction records. Only the 65 OSIC fibrosis fitting patients have the paired imaging used by that expansion; COMET has no CT, NHANES has no CT, and the TCGA image pilot is not used in the clinical expansion.

TCGA and CT-PET are lung-cancer auxiliary resources. Reported obstruction or FEV1 values do not establish early-COPD diagnosis or longitudinal fibrosis validation. RIDER/NLST are engineering cohorts. RadGenome report/VQA rows and its 2,256-example LLM subset overlap source provenance and are not additional independent clinical patients.

## Raw files and reproducibility

| Local raw directory | Files currently present | Bytes currently present |
| --- | ---: | ---: |
| `data/raw/public/ct_pet_ventilation` | 1,027 | 539,793,450 |
| `data/raw/public/ct_rate_partial` | 14 | 102,151,024 |
| `data/raw/public/geo_fibrosis_clinical` | 3 | 1,900,390 |
| `data/raw/public/nhanes_spiro` | 24 | 33,538,950 |
| `data/raw/public/nlst` | 20,928 | 11,019,281,862 |
| `data/raw/public/nlst_clinical` | 18 | 26,137,613 |
| `data/raw/public/osic_fibrosis` | 34,290 | 23,994,676,997 |
| `data/raw/public/radgenome_text` | 14 | 279,084,705 |
| `data/raw/public/rider_lung_ct` | 81,173 | 42,825,689,134 |
| `data/raw/public/tcga_pft_clinical` | 10 | 1,385,943 |
| `data/raw/public/tcga_pft_ct_pilot` | 436 | 229,988,722 |

These byte counts include source metadata within each directory. They are disk counts, not independent clinical information. Prior image-integrity and pixel-decode receipts remain authoritative for their recorded checks; this census does not repeat a full raw-image rehash or pixel decode.

Rebuild with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/summarize_cohorts.py`. Outputs: JSON, CSV. Each input metadata/clinical table has a runtime SHA-256 receipt in the JSON; no patient rows, identifiers or predictions are written to these reports.

Runtime consistency checks: 24/24 passed. The user's separately reported cohort is not yet linked or counted. Access alternatives are described in [external cohort feasibility](EXTERNAL_COHORT_FEASIBILITY.md).
