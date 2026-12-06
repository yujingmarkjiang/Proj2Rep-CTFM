# Lung CT data acquisition and permitted scientific use

Acquisition date: 2026-11-14 UTC. This is a research data workspace, not a validated clinical system.

## Downloaded assets

Live completion status is authoritative in `data/manifests/*_verification.json` and `metadata/dataset_download_status.json`. A selection manifest is a download plan; it is not by itself evidence that images have arrived.

| Asset | Selection | Expected image size | Intended role |
|---|---|---:|---|
| RIDER Lung CT | All native CT in IDC index data 25.0.5: 32 participants, 100 studies, 561 series, 81,173 instances | 42,825,689,134 bytes | Same-day repeatability, acquisition/reconstruction robustness, technical negative controls for disease change |
| NLST pilot | 50 deterministically selected participants with at least two CT studies; one native CT series per study: 144 studies/series, 20,928 instances | 11,019,281,862 bytes | Longitudinal ingestion, registration and workflow development; not a powered clinical evaluation cohort |
| NLST public clinical subset | Official TCIA `package-nlst-780.2021-05-28.zip`, includes five CSV tables and dictionaries | 2,288,533 archive bytes | Patient characteristics, screening quality, nodule findings and available cancer outcomes |

Both imaging selections carry **CC BY 4.0** in the IDC index. Attribution is required. Original collection pages and index source DOIs are retained; consult the primary collection pages for citation requirements. The clinical subset is linked from the TCIA NLST page and is not the complete CDAS dataset.

## Provenance and reproducibility

- IDC client pinned to `idc-index==0.13.5`, with packaged index `idc-index-data==25.0.5`.
- Selection manifests preserve the actual series UID, patient ID, study UID, source DOI, license, cloud URL, instance count and byte size.
- RIDER source: https://www.cancerimagingarchive.net/collection/rider-lung-ct/ ; DOI https://doi.org/10.7937/K9/TCIA.2015.U1X8A5NR .
- NLST source: https://www.cancerimagingarchive.net/collection/nlst/ ; DOI https://doi.org/10.7937/TCIA.HMQ8-J677 .
- Clinical ZIP source: https://www.cancerimagingarchive.net/wp-content/uploads/package-nlst-780.2021-05-28.zip .
- Original TCIA source-page HTML snapshots are in `metadata/access_and_licenses/`.
- The downloader saves a SHA-256 of the selection manifest. The clinical package has a file SHA-256 and passed archive CRC validation.
- Imaging verification compares **every selected series** against expected file count and byte totals, then checks one DICOM header and UID per series. This does not replace full pixel/geometry QA or clinical annotation review.
- All 102,101 downloaded DICOM files also have locally computed SHA-256 hashes in `data/manifests/{rider_lung_ct,nlst}_files.sha256`. These support later local integrity checks; independent provider-side cryptographic checksums were not compared.

Commands, from the project root:

```bash
.venv/bin/python scripts/download_idc_lung.py --cohort rider_lung_ct --download
.venv/bin/python scripts/download_idc_lung.py --cohort nlst --patients 50 --download
.venv/bin/python scripts/download_idc_lung.py --cohort rider_lung_ct --verify-only
.venv/bin/python scripts/download_idc_lung.py --cohort nlst --patients 50 --verify-only
.venv/bin/python scripts/download_nlst_clinical.py
.venv/bin/python scripts/download_verify_hashes.py
```

The downloader refuses to overwrite a changed selection manifest and limits each requested cohort to 70 GiB by default. It never requests the full NLST collection.

## Important scientific limits

**RIDER** contains lung-cancer patients with short-interval repeat CTs, multiple reconstruction settings and localizers. Do not call the number of series the number of independent patients. Do not treat same-day differences as biological progression. No claim is made that the full current TCIA collection and packaged IDC index contain identical assets. All native CT series were acquired, so preprocessing must identify and exclude localizers using DICOM geometry/image type.

**NLST pilot** is a convenience technical sample, selected by sorted de-identified patient identifier, not a representative diagnostic cohort. Eligible participants had at least two CT studies, creating follow-up selection. The largest native series with at least 40 instances was selected per study; this is a reproducible pilot rule, not a validated optimal reconstruction policy. Review kernel, slice geometry, image quality and lung coverage before modeling. Participants can have several series or time points; all must stay in the same split. The pilot has only one participant represented in the supplied cancer-event table, so it cannot support credible cancer outcome training or treatment-effect estimation.

**Clinical linkage:** `metadata/dataset_nlst_pilot_*.csv` filters public tables by `pid`, matching the 50 imaging PatientIDs. The participant table matches all 50; the screening table has 144 rows. Link visits with the trial `study_yr` and acquisition metadata after confirming the dictionary; do not assume file-order alignment. Dictionaries remain alongside the source clinical tables. The public subset does not supply the lung-function and comparative treatment endpoints required for the proposed fibrosis project.

**Early disease labels and treatment validation:** Neither downloaded imaging collection supplies adjudicated early fibrotic ILD labels, longitudinal FVC, randomized antifibrotic treatment arms or a validated treatment-benefit target. Local clinical cohorts, independent adjudication and appropriate comparator data remain necessary. A large pretraining corpus cannot substitute for these labels.

**Foundation-model pretraining overlap:** The official TANGERINE supplementary dataset list includes RIDER Lung CT (32 participants), OSIC and NLST-LSS. These collections must not be presented as unseen external validation of TANGERINE. They remain useful for technical development and pretraining-seen robustness experiments. See `metadata/models_sources/tangerine/PRETRAINING_DATASETS.json`; check actual scan/participant overlap before any broader generalization claim. Pretraining overlap for other backbones must also be assessed separately.

## Priority data requiring access or credentials

| Dataset | Value | Current access status |
|---|---|---|
| CT-RATE | 25,692 noncontrast volumes before reconstruction expansion; reports/metadata; useful for CT representation learning | Authorized account access verified; two corrected-v2 training volumes acquired within a 256 MiB cap. Full collection not downloaded. Dataset card is CC BY-NC-SA 4.0 with additional access conditions. https://huggingface.co/datasets/ibrahimhamamci/CT-RATE |
| OSIC pulmonary fibrosis progression | Baseline CT with repeated FVC; fibrosis forecasting prototype | Authenticated metadata download passed after the user accepted competition rules. Full acquisition/validation/ZIP cleanup is recorded in `results/osic_download/summary.json`. https://www.kaggle.com/competitions/osic-pulmonary-fibrosis-progression/data |
| COPDGene | Inspiratory/expiratory CT and longitudinal pulmonary outcomes | Controlled access / approved study processes. No participant data downloaded. https://copdgene.org/ |
| SPIROMICS | Paired respiratory CT, physiology and longitudinal outcomes | Application and data/image availability must be confirmed. No participant data downloaded. https://biolincc.nhlbi.nih.gov/catalog/spiromics/ |

Access checks are recorded in `metadata/access_and_licenses/ct_rate_api_metadata.json` and `osic_access_probe.json`. No secrets or user credentials are stored in these files.

### Authorized bounded CT-RATE sample

`data/manifests/ct_rate_partial.json` records two distinct official training patients and matched, weak report-derived presence questions. Their corrected-v2 NIfTI volumes plus correction/exclusion notes total 102,150,383 bytes (about 97.4 MiB), below the requested 256 MiB cap. Selection chose the smallest positive/negative examples among the first 30 eligible prepared training records; this convenience sample is for execution checks only. Raw files match pinned provider LFS SHA-256 and byte sizes; full NIfTI arrays were decoded and checked for finite intensities and valid geometry.

Use `dataset/train_fixed/` rather than the original uncorrected release. The provider's correction note explains missing HU slope/intercept in v1; v2 embeds the correction in NIfTI headers. `nibabel.get_fdata()` applies that header scaling, so do not apply it again. Known non-chest volumes were excluded. The engineering cache reorients to SPL and interpolates a whole-volume 64-cube; this coarse input does not establish lesion sensitivity.

`scripts/ct_rate_features.py` produced 512-dimensional features from the original frozen CT-FM and verified its parameters and buffers stayed exactly unchanged. Feature provenance is `data/manifests/ct_rate_partial_features.json`. Credentials are not embedded in either script or any project manifest. To acquire the bounded sample with an authorized `HF_TOKEN`, run `.venv/bin/python scripts/download_ct_rate_partial.py`.

The original full-download re-audit in `results/download_reaudit_20261114/` predates these new acquisitions. CT-RATE, OSIC and the new NV-Reason-CT checkpoint have separate acquisition/integrity records; do not treat the earlier inventory counts as current totals.

### OSIC acquisition and forecasting scope

The authenticated metadata test found 176 training patients and 1,549 longitudinal FVC rows. The full official competition archive was explicitly authorized and acquired: **34,290 files, 23,994,676,997 bytes**, including 34,287 DICOMs. `scripts/download_osic.py --download --workers 8` downloads one resumable source archive, checks its advertised size and provider MD5, validates ZIP member paths/CRCs, verifies all extracted hashes and file sets, attempts every DICOM decode and checks CSV-to-folder patient linkage. Verified source-faithful extraction and atomic promotion permit archive deletion, with any confirmed publisher-quality defect separately recorded and retained verbatim. Acquisition provenance and cleanup evidence are in `results/osic_download/summary.json` and `data/manifests/osic_provenance.json`.

**Source-quality warning:** 34,286 DICOMs decoded successfully; `train/ID00052637202186188008618/4.dcm` has corrupt JPEG Lossless entropy data and is rejected by both pylibjpeg and SimpleITK/GDCM. An official individual-file re-download is byte-identical, confirming an intrinsic source defect rather than transfer damage. The raw slice is preserved unchanged. `results/osic_download/source_quality.json` records the exact path, checksum, decoder failures and re-download evidence. The subsequent forecasting pipeline explicitly excludes its entire patient from model inputs, with the reason recorded in the feature manifest; no raw files are removed or repaired. All 34,290 originals remain present and byte/CRC checks passed. The redundant 14,332,865,109-byte source ZIP and 725,111 bytes of completed temporary metadata were removed; the acquisition work directory is gone.

The provider rate-limited exhaustive per-file listing. The acquisition therefore uses the **official full-archive central directory** as the complete member inventory, while independently comparing sizes for 13,200 provider-listed files. The full provider archive MD5 and advertised byte count are checked separately. The reports explicitly distinguish these checks; a locally generated member SHA-256 is not an independent publisher hash for that member.

OSIC supports a fibrosis/FVC forecasting prototype, not early-COPD diagnosis or comparative treatment-benefit validation. Its provided test files are a format sample copied from training, so they are not an independent test cohort. All visits/scans from a patient must remain together. `Weeks` can be negative relative to the CT: define the prediction landmark and available baseline measurements before selecting future FVC targets. Do not leak later FVC into baseline features or infer treatment effects from progression alone. TANGERINE's reported pretraining includes OSIC; audit each backbone separately before any external-validation claim.

## Public CT-report text for an LLM adaptation pilot

Official repository: https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT . Pinned revision: `9f7043ea46a5bfa1adc5f209be017fd085527b28`.

The repository is ungated at acquisition. Twelve CSVs (region reports, case disorders and presence/abnormality/location/size annotations) plus README and a provider presence-question template have been acquired under `data/raw/public/radgenome_text/`. Source CSVs total about 279 MB, covering 24,128 training and 1,564 validation volumes. No CT-RATE images were downloaded through this task.

**Terms:** Although the dataset card carries `cc-by-4.0`, its README embeds additional academic/research/education-only, no-commercial-exploitation-without-permission and no-dataset-redistribution conditions copied from CT-RATE. Keep the corpus local to this research workspace and review provider permissions before sharing data or deployment artifacts. Do not imply that the permissive license tag removes the additional terms.

Training annotations are primarily generated using automated models. The provider states grounded reports and VQA in the official validation set underwent manual verification; we have not independently audited that assertion. These are not treatment labels or evidence of early-disease diagnostic performance.

`scripts/download_prepare_radgenome_pilot.py` prepares a text-only lung-region presence-QA pilot from provider reports, original Yes./No. labels and the provider question template. It preserves source rows, volume and patient grouping, excludes rows without literal evidence or consistent simple negation, and keeps one example per patient. The selected partitions have 2,000 training, 128 validation and 128 test examples; official training supplies training only, and official validation is separated by patient into validation/test. See `metadata/dataset_llm_pilot.json` for actual completed counts and limitations. Exact normalized context and QA duplicates are removed across all selected partitions. This filtering is heuristic and does not guarantee complete entailment correctness.

The presence CSVs contain 550,585 training rows and 34,463 official-validation rows. Filtering retained 56,243 and 3,808 eligible candidate rows, respectively. Exclusions, in sequential filter order, were:

| Exclusion | Training rows | Official-validation rows |
|---|---:|---:|
| Outside lung regions | 416,508 | 25,928 |
| Invalid or complex finding | 7,683 | 536 |
| Finding list or context length restriction | 66,561 | 4,052 |
| No literal finding evidence | 1,571 | 42 |
| Negation conflict or ambiguity | 1,536 | 63 |
| Uncertain evidence wording | 483 | 34 |

Sampling is deterministic and balanced: 1,000 Yes./1,000 No. training examples, 64/64 validation, and 64/64 test. Each example comes from a distinct patient. The source report remains the context; source labels are not re-created from presumed disease absence. No tuning examples are drawn from the final test partition. Provider-validation patient IDs are hash-partitioned before sample selection. This introduces a convenience-sampling distribution and should not be interpreted as natural clinical prevalence.

Run `scripts/download_verify_text.py` to check every source file against the pinned repository's provider Git/LFS content identifiers and byte size, and to check every selected JSONL answer, context, volume, region, template and row ID against the acquired CSVs. The verification report is `metadata/dataset_text_verification.json`. It also records source SHA-256, JSONL hashes, schema checks and zero observed patient/context/QA overlap across selected partitions. These integrity tests do not establish clinical correctness.

This initial task tests text evidence extraction and adaptation mechanics. It does not train an image-based diagnosis or treatment-guidance model. Compare with the unmodified pretrained LLM and a question-only baseline, since finding vocabulary can itself reveal common answer patterns.

## Directory policy

Keep provider originals under `data/raw/`, immutable in normal analysis. Store conversion outputs under `data/interim/`, harmonized/resampled data under `data/processed/`, series provenance under `data/manifests/`, and participant-level partitions under `splits/`. Do not put identifiable local treatment records into public version control. Preserve provider IDs for linkage in the protected data layer; use project pseudonyms in shared results.
