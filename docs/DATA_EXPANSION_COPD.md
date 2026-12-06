# Additional COPD and CT–lung-function data

Checked 2026-11-14 against source-owner pages and primary publications. The existing NHANES cohort has 657 quality-controlled, bronchodilator-selected adults. Additional CT images without physiological labels do not increase that supervised sample size. Permitting overfitting changes the optimization preference, not the meaning of the available labels.

## Acquired now

### Public TCGA LUAD/LUSC physiology

The pinned cBioPortal DataHub TCGA lung releases contain **1,026 clinical patients** (522 LUAD and 504 LUSC). The original NCI enrollment form defines FEV1/FVC fields as **percentages**. Strict preparation accepts only `5 < ratio_percent <= 100`, then divides by 100. Fraction-like, tiny, zero and above-100 values remain in the raw audit and are excluded without guessed unit repair. This yields **179 recorded post-bronchodilator ratio labels**, including 65 below 0.70, and 174 records with both pre/post ratios. [Source commit](https://github.com/cBioPortal/datahub/tree/b07a06d177d5985a9d616f10f680f25e979e81a4/public), [NCI enrollment form, page 4](https://gdc.cancer.gov/system/files/public/file/LUAD%20Enrollment%20Form.pdf).

The two clinical payloads match their pinned Git LFS SHA-256 identifiers and byte counts exactly. Both per-study license notices identify the **Broad Institute GDAC TCGA Analysis Pipeline License**; they are preserved, rather than describing these files as CC-BY/CC0. Predictors contain only age, sex, smoking, pack-years and available **pre** PFT values. Absolute FEV1/FVC volumes are unavailable and remain missing. Post values are separate targets. All source rows, exclusions and missing outcomes are preserved; a missing post test is not a negative label. These are selected lung-cancer patients without spirometry quality grades, not a representative or clinically adjudicated COPD cohort.

The IDC catalogue has qualifying native CT for 58 LUAD and 37 LUSC patients, of whom 64 match this clinical release. **Only six** of the 179 strict post-ratio candidates have qualifying linked CT; cohort modality totals must not be mistaken for paired sample counts. Barcode linkage does not establish that a scan and PFT were contemporaneous or before treatment.

A separate bounded TCGA pilot downloaded **3 patients / 3 axial-appearing CT series / 436 instances / 229,988,722 bytes**. It contains one obstruction-positive and two negative cases for engineering, not prevalence estimation. It uses the first three eligible IDs and the largest series after excluding coronal/sagittal/MPR descriptions. All pixels, HU finiteness, identifiers, spacing, file hashes and IDC byte/count checks pass. Source clinical rows and active expanded-training inputs were not changed by image acquisition.

- 179 normalized training candidates
- All 1,026 audit records
- Public source, unit and exclusion manifest
- Candidate CT series catalogue
- TCGA pilot image validation
- [TCGA preparation script](../scripts/prepare_tcga_pft.py), [bounded image acquisition](../scripts/download_tcga_pft_pilot.py)

### Small independent TCIA CT/function cohort

The public **CT-vs-PET-Ventilation-Imaging** collection adds a small independent source of CT linked to measured lung function. Its official spreadsheet has 20 subject rows: **17 FEV1 percent-predicted values** and **13 values in a companion `Volume (L)` column**. It does not provide FVC, FEV1/FVC, bronchodilator status or spirometry quality grades. The companion volume's physiological name is not explicit in the sheet, so it is preserved as `reported_volume_l` and is not used as FVC or a COPD label. These are lung-cancer radiotherapy patients, with one cross-sectional PFT rather than future-function follow-up. [Official TCIA collection](https://www.cancerimagingarchive.net/collection/ct-vs-pet-ventilation-imaging/).

Downloaded and validated a bounded pilot: **3 patients, 6 native inhale/exhale breath-hold CT series, 1,023 DICOM instances, 539,451,774 bytes**. All pixels decode; patient/series/SOP identifiers, byte totals, slice counts, orientations and spacing pass the recorded checks. Every instance has a local SHA-256. IDC byte/count matching is not a provider cryptographic checksum. Patient 03 has little breath-hold motion and patient 05 has unequal paired slice counts; both source caveats remain visible. No archive or temporary extracted copy is retained.

- PFT and source manifest
- Prepared 20-subject metadata
- Pilot pixel validation
- Selected native series
- Per-instance hashes
- [Reproducible acquisition/preparation script](../scripts/prepare_ct_pet_ventilation.py)

The three selected IDs are the first lexicographically ordered subjects with both reported PFT values: CT-PET-VI-01, CT-PET-VI-03 and CT-PET-VI-05. Selection did not use model predictions. The 17 verified percent-predicted labels can support a separately named auxiliary image–function task; they cannot be merged into the existing FVC or post-bronchodilator-obstruction target. A suitable pretrained image encoder can process the native CT later. The rest of the collection was not downloaded.

## Sources worth pursuing

| Source | Useful actual information | Access verified now | Decision |
| --- | --- | --- | --- |
| **BIGR DLCST / Frederikshavn** | Released CT-derived ROI feature bags: 600 DLCST subjects and 16 Frederikshavn subjects described in the primary paper. Fifty ROIs per scan; 320 Gaussian-scale-space or 256 intensity features; spirometry-linked patient COPD labels. | Owner asks for email registration before download. Research/education use is free; redistribution and commercial use are prohibited. | Closest modest-size CT/COPD expansion. It supplies engineered features, not raw CT or NV-Reason embeddings. No registration email was sent. [Owner](https://bigr.nl/research/projects/copd/), [primary dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7944588/). |
| **COPDGene** | Original cohort 10,198; paired inspiratory/expiratory CT, FEV1/FVC, FEV1, FVC, symptoms and longitudinal outcomes. | Individual-level access is controlled. The study describes approved internal requests and a dbGaP route. dbGaP requires an eligible institutional investigator, research-use request, institutional signing and DAC approval. | Strong priority for a fully supervised multimodal COPD study; advertised cohort size is not an authorized local sample count. [Protocol/access](https://copdgene.org/P4/1_COPDGene_10.0_Protocol_Jun_13_2023.pdf), [dbGaP phenotype catalogue](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/GetListOfAllObjects.cgi?object_type=dataset&study_id=phs000179.v1.p1), [access process](https://www.grants.nih.gov/policy-and-compliance/policy-topics/sharing-policies/accessing-data/dbgap). |
| **SPIROMICS** | BioLINCC lists 2,863 participants across nonsmoker, smoker-without-COPD and COPD groups. Study offers physiology, CT and longitudinal research data. | Direct image/data access requires an executed UNC Data Materials and Distribution Agreement and an account; some requests also require forms/proposals and service fees. The exact image release must be confirmed. | Strong complementary cohort. BioLINCC catalogue availability does not imply an immediate anonymous CT download. [BioLINCC](https://biolincc.nhlbi.nih.gov/studies/spiromics/), [owner access rules](https://spiromics.org/spiromics/obtaining-data). |
| **CanCOLD** | Baseline cohort 1,561; repeated spirometry, CT at selected visits, symptoms and frequent exacerbation follow-up. Actual paired/eligible counts depend on endpoint. | Substudy proposal and review; cost recovery. Current owner policy says data cannot be shared outside Canada; international projects are analyzed locally by CanCOLD staff. | Scientifically valuable; local downloading may not fit this workspace. [Measurements](https://cancold.ca/for-researchers-data-overview/), [current access/geographic rule](https://cancold.ca/data-access/), [primary cohort analysis](https://pubs.rsna.org/doi/10.1148/ryct.250060). |
| **MESA Lung** | Owner table lists lung CT at exams 5/6/7 with counts 3,122/3,260/1,264 and spirometry at exams 4/5/6/7 with counts 3,600/3,220/2,564/1,444. These are component counts, not matched patients. | Approved MESA proposal plus signed DMDA, or controlled repository access. Image scope and participant linkage require checking. | Useful broad-population external cohort, but not an unrestricted 6,814-person paired CT/PFT release. [Component table](https://mesa-nhlbi.org/about/components), [access rules](https://mesa-nhlbi.org/node/858), [dbGaP study](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs003288.v1.p1). |
| **NLST / ACRIN** | Large public CT archive and an existing local imaging subset. Spirometry is not verified in the five public clinical tables already acquired here. | Complete participant-level clinical datasets require an approved CDAS project and transfer agreements; only a subset of clinical data is anonymous/public. | Do not turn CT emphysema or self-report into confirmed post-bronchodilator COPD labels. [NCI dataset/access page](https://cdas.cancer.gov/datasets/nlst/). |
| **DIR-Lab COPDGene 10 cases** | Inspiratory/expiratory CT pairs and manual registration landmarks. | Current owner routes users to a request form and password-protected downloads. Its page does not provide a spirometry table. | Useful registration engineering, not a large new independently labeled COPD cohort. COPDGene overlap must be recognized. [Current Emory owner page](https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/downloads-and-reference-data/copdgene.html). |
| **UK Biobank** | FEV1 field 3063 and FVC field 3062 each currently list 457,010 participants across visits. Values require QC and are not automatically post-bronchodilator COPD labels; no matched lung-CT release was established here. | **New applications are currently paused**, according to the official page last updated 22 October 2026; reopening is intended in late 2026. Approved access is normally via UKB-RAP and fees apply. | Potentially large clinical/curve source, not an immediate local CT/PFT expansion. [FEV1](https://biobank.ndph.ox.ac.uk/showcase/field.cgi?id=3063), [FVC](https://biobank.ndph.ox.ac.uk/showcase/field.cgi?id=3062), [current application status](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/). |
| **ELCAP public 50 CTs** | Low-dose scans with radiologist nodule locations. | Public owner download exists. | No paired spirometry/COPD labels identified; does not solve the supervised-data shortage. [Cornell owner description](https://www2.via.cornell.edu/databases/lungdb.html). |

The machine-readable source list is metadata/more_copd_data_sources.json. No controlled-access application, account registration, data-use agreement or message to a data owner was submitted. Unverified Kaggle/GitHub copies are not substituted for an owner's stated access conditions.

## Suggested next data use

1. Keep the new public CT/PFT source separate for an explicitly auxiliary FEV1-percent-predicted task, and preserve the cancer-population/measurement limits.
2. Prioritize lawful access to the modest BIGR feature cohort if a CT-linked COPD endpoint is needed quickly; its feature projection must be separately fitted, rather than pretending it is a native NV-Reason feature bank.
3. Prepare institutional COPDGene or SPIROMICS access for enough paired physiology and CT to train and evaluate disease-specific imaging decisions. Fresh external evaluation is more informative than counting repeat visits, ROIs or CT slices as independent patients.
4. If broadening NHANES quality/age inclusion, version that as a new cohort definition and retain quality/age strata. Adults under 40 and lower-quality tests do not silently become extra cases for the original 40–79, A/B-quality endpoint.
