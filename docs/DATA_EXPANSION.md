# Additional data acquired and used

This expansion adds 252 patient records to the fitting corpus: 73 COMET-IPF records and 179 TCGA lung-cancer records with usable reported post-bronchodilator ratios. The fitting set grows from 318 to 570 records: 138 fibrosis trajectories and 432 obstruction examples. The original 262 validation records are unchanged. New sources do not establish cross-study identity independence or a fresh external test.

| Source | Acquired and verified | Use in this expansion |
| --- | --- | --- |
| [GSE132607 / COMET-IPF](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132607) | 73 eligible clinical trajectories and 195 future FVC observations | All 73 added to fitting. FVC liters converted to mL using the official COMET trial protocol; nominal 4/8/12-month visits converted to weeks. No CT is available. |
| [TCGA LUAD/LUSC clinical data](https://github.com/cBioPortal/datahub/tree/b07a06d177d5985a9d616f10f680f25e979e81a4/public/luad_tcga) | 1,026 source records; 179 post-BD ratios passing the declared strict percent-field checks | All 179 candidates added to fitting. Cancer-cohort source and missing absolute volumes are explicit. Only six eligible records match a native CT series in IDC; CT/PFT timing is unverified. |
| [CT-vs-PET-Ventilation-Imaging](https://www.cancerimagingarchive.net/collection/ct-vs-pet-ventilation-imaging/) | 20 PFT metadata records, 17 FEV1-percent-predicted values; inhale/exhale CT pilot for three patients | Auxiliary image/function data, not the current two task targets: no released FVC, ratio or BD-status fields. Three image pairs pass full pixel/count/byte/hash checks. |
| [GSE93606 / Royal Brompton IPF](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93606) | 77 clinical baselines: 57 IPF and 20 controls | Baseline auxiliary data only. Released follow-up PFT values are missing, and inconsistent progression coding is quarantined. |

The GEO metadata download excludes large expression arrays. The TCGA clinical tables are pinned to a repository commit and verified against their Git LFS SHA-256 identifiers and byte lengths. Clinical TCGA data retain the per-study Broad GDAC license; it is not replaced by the imaging license. TCGA percentage fields contain invalid, ambiguous and apparently mistyped entries, which remain in raw data and are excluded from the strict training candidates. No absolute FEV1/FVC volumes or missing post-test labels are invented.

COMET's ever-smoking indicator does not distinguish current from former smoking. The new input adapter preserves that uncertainty with missing-feature masks. Its study week zero means the clinical enrollment visit, not an invented CT acquisition. TCGA inputs expose only baseline demographics and available pre-BD measurements; post-BD fields enter targets only. Source-specific prompts, missing modalities and original fitted numeric preprocessing are preserved in [expanded inputs](../src/lungct/expanded_inputs.py).

The versioned 570-record manifest pins the exact fitting/validation files and their source records. Original calibration, stress-test and temporal-test records are not used in the new fitting. All new COMET/TCGA candidates are assigned to fitting under the user's accepted high-fit research scope; there is no new COMET/TCGA holdout or independent validation claim.

## Actual training

The deliberate capacity run completed 200 epochs and 1,600 updates on eight B200 GPUs with no early stopping. It saved best-training, best-validation and final checkpoints separately. COPD fitting accuracy reached 100%; the single-linear-slope FVC head reached approximately its nonzero within-patient error floor. Capacity results.

The expanded run completed 100 full epochs and 1,400 optimizer updates on all eight GPUs using every one of the 570 fitting records. It warm-started the capacity run's best-training checkpoint, keeping foundation weights frozen while fine-tuning adapters and task modules. Its fit-selected epoch 99 reached FVC MAE 90.90 mL and COPD fitting AUROC/accuracy 1.0. At the same checkpoint, unchanged-validation FVC MAE was 184.48 mL and COPD AUROC was 0.8505. This is the substantial overfitting accepted for the research fit, not evidence of improved clinical generalization. [Expanded configuration](../configs/lung_expanded_fit.json), expanded results.

New checkpoints do not inherit old calibrated intervals. The original validated engineering artifacts and previous default checkpoint remain preserved; the high-fit research model has its own named artifacts.

## Larger sources and actual access

The most relevant larger sources still require owner or institutional access: COPDGene/SPIROMICS for paired CT and physiology, LTRC for ILD/COPD with CT/PFT, and OSIC Cloud/PFF/ILD registries for fibrotic disease follow-up. BIGR supplies a smaller CT-feature cohort after owner registration; it is not a downloadable native NV-Reason feature bank. MedGIFT and AIIB23 require agreements or registration, and possible OSIC overlap needs checking before counting additional patients.

Current access details and primary links are recorded in [COPD sources](DATA_EXPANSION_COPD.md) and [fibrosis sources](DATA_EXPANSION_FIBROSIS.md). No emails, applications, owner messages or institutional assertions were submitted. The [2027 CT-PFT challenge proposal](https://zenodo.org/records/19851953) is a proposal PDF, not an available patient-data download.

Provenance and quality receipts: GEO clinical data, TCGA clinical data, CT/PET image pilot, TCGA image pilot, dataset registry.
