# Public-data adaptation pilot

Version: 2026-11-14. This is a technical training/evaluation protocol. It does not validate early diagnosis, treatment selection, treatment benefit, or clinical deployment. Private clinical data will be added later under the separate study design.

## Available foundation and data

The verified initial imaging collection contains 32 RIDER participants with repeated/reconstructed CT and 50 NLST participants with 144 serial CT series. There are 82 independent public participants, not 82,000 independent training observations. The full downloaded RIDER set includes localizers and derived series; usable axial volumes must be selected before training. Consult the manifests rather than hard-coding a usable-volume count.

Start with the downloaded CT-FM feature extractor; use the frozen original checkpoint as the main baseline and teacher. Its broad IDC pretraining may overlap these public collections. TANGERINE explicitly includes RIDER/NLST in its pretraining sources. A patient held out from this adaptation run is therefore an **adaptation-held-out participant**, not necessarily a foundation-pretraining-unseen external patient. Public engineering results must carry that qualification.

## First meaningful question

**Can limited adaptation reduce sensitivity to reconstruction/repeat acquisition while retaining noncollapsed and informative CT features?**

This can be tested now without inventing diagnosis or treatment labels. It supports a future longitudinal clinical study by testing whether apparent image-feature change can be caused by technical variation. It is not itself a novel clinical finding: anatomy-aware lung CT self-supervision has precedent, including [DrasCLR](https://doi.org/10.1016/j.media.2023.103062).

## Pair construction and partitions

- Make deterministic patient-level train/validation/test manifests before fitting, approximately 65/15/20%, stratified by collection where possible; record actual counts and seed. Keep every phase, reconstruction, visit and source duplicate of a patient in one partition. Deduplicate by acquisition/source relations and image hashes before splitting.
- RIDER positives: independently verified same-acquisition reconstructions or true same-day test-retest volumes. Patient ID plus matching StudyDate alone is insufficient to prove an acquisition pair; examine acquisition/source metadata, reconstruction settings, geometry and protocol descriptions. Exclude localizers, nonvolumetric views, incompatible coverage and failed series.
- NLST positives: two conservative augmentations of **one** volume. Do not force annual visits to have identical features; this could remove genuine progression. Serial visits remain in the same patient partition.
- Use one canonical axial orientation and documented HU/spacing preprocessing, with matching anatomical coverage for true pairs. Preserve quantitative values in raw/processed data. Never silently mix contrast phases or unrelated acquisition settings.
- Where sample support permits, hold a reconstruction family or scanner group out of adaptation as a separate stress test. If a subgroup has only one or two patients, report that fact rather than calling it a robust domain-validation cohort.

## Minimal training objective

Freeze most of the pretrained encoder initially. Adapt its final block or a small residual adapter, plus a projection head. A simple objective is:

`L = L_pair + lambda_teacher * L_teacher + lambda_var * L_variance + lambda_cov * L_covariance`.

`L_pair` aligns features from valid positive pairs; use cosine distance for normalized features. `L_teacher` anchors the student's pooled representation to the frozen pretrained representation for the corresponding unaugmented/canonical view. This constrains catastrophic drift but is only a preservation proxy. Variance and covariance penalties act on **unnormalized** projector features, following the established [VICReg formulation](https://arxiv.org/abs/2105.04906); applying unit-variance targets to unit-normalized vectors would be inconsistent.

Apply true reconstruction-pair alignment only where verified. For volumes without verified pairs, use conservative same-volume augmentations. Avoid arbitrary large rotations, crops that remove small lesions, HU shifts that alter disease-density signatures, left/right swaps or synthetic pathology edits. Augmentation invariance and acquisition invariance are different evidence.

Record all loss weights, trainable parameter names/counts, learning rates, preprocessing, augmentation limits, seed, effective batch and optimizer updates. Use a bounded training budget with regular validation and retain the best validation checkpoint alongside the final checkpoint. A zero-step frozen baseline may outperform adaptation; report that outcome rather than selecting a favorable test metric.

## Useful use of eight GPUs

Use either distributed training with explicit global-batch statistics or independent ablations/seeds in parallel. For VICReg, gradient accumulation alone does not increase the batch used for variance/covariance estimation: gather features across devices with an appropriate differentiable implementation. Avoid treating several views of one person as independent participants in covariance interpretation or uncertainty estimates.

A useful experiment set is: frozen pretrained baseline; augmentation-only adaptation; true-pair adaptation; true-pair adaptation plus teacher anchoring. Repeat trainable conditions with independent seeds where feasible. Distribute these runs across GPUs if a single small-cohort DDP job would mostly duplicate overhead. An eight-GPU run increases throughput, not clinical sample size.

## Locked evaluation

Evaluate the pretrained and adapted representations through the same pipeline, including the encoder representation **before** the projector. A projector-only improvement does not establish a better deployable encoder.

| Question | Minimum measurements |
| --- | --- |
| Does true-pair drift fall? | Paired cosine distance and normalized Euclidean drift; per-patient aggregation; separate reconstruction and independent retest results; paired bootstrap confidence intervals over participants |
| Did features collapse? | Between-patient variance, covariance spectrum, effective rank and distribution of unrelated-patient distances; report finite-sample rank ceiling `min(dimension, patients-1)` |
| Are people still distinguishable? | Held-out pair retrieval with a distinct reconstruction/retest as the positive; patient-level recall@1/5 and mean reciprocal rank; same-scanner/collection hard distractors where available |
| Is retained signal useful? | Frozen-feature probes against genuine held-out anatomical or pathology annotations if available, using training-only probe fitting and model selection; compare with original features |
| Is robustness broad? | Stratify by kernel, thickness, scanner and collection; report unsupported/missing strata and quality-failure counts |
| Is adaptation stable? | Baseline/best/final checkpoints, validation curves, seed variation and evidence of negative transfer |

Interpret ICC cautiously for small held-out groups and arbitrary embedding coordinates. Retrieval can exploit patient anatomy and does not prove disease sensitivity. Teacher anchoring, lung-volume descriptors and image-quality checks do not prove preservation of small lesions or early fibrosis. If genuine pathology labels are unavailable, explicitly report that pathology preservation has not been evaluated. Never select the checkpoint on the locked test set.

The engineering success condition is reduced true-pair drift without material deterioration of between-patient separation and independently measured retained signal. Define acceptable margins before examining test results. If no labeled preservation task is available, the conclusion is limited to technical feature stability, with negative-transfer uncertainty unresolved.

## LLM adaptation runs are separate

If actual public chest-CT report text is obtained, fine-tune Qwen with a report-grounded extraction task: explicit findings, location, negation/uncertainty and supporting evidence spans. Use only findings present in the source. Match reports to images through verified identifiers; a report's label-generation date and provenance must be documented. Split by patient/source document before creating instruction examples. Evaluate span grounding, negation errors, unsupported additions and structured validity against independent annotations, comparing the original model and deterministic extraction baselines.

Without real CT reports, [MedQuAD](https://github.com/abachaa/MedQuAD) can support a separate educational QA or retrieval experiment. Its repository is CC BY 4.0 and contains questions from NIH sites; answers were removed from three copyrighted MedlinePlus subsets. Use only provided nonempty answers and retain source URLs; do not reconstruct missing answers from mirrors. Split by source document and topic/entity where practical, because random question splits can leak paraphrases. Score grounding and answer correctness on held-out sources. This is not CT-report supervision, multimodal alignment or personalized treatment validation.

Do not fabricate patient reports, treatment recommendations or counterfactual outcomes to obtain a training target. Public QA performance cannot substitute for the imaging benchmark or the later clinical benefit study.

## Required artifacts and claim boundary

Save immutable input/split manifests, base-checkpoint hashes, training configuration and logs, learned adapter/encoder checkpoints, full evaluation JSON/CSV and representative quality-reviewed pairs. Mark every resulting checkpoint `research_only`; include the pretraining-overlap and small-cohort limitations in its model card.

This pilot can demonstrate that training completed and quantify its technical effects. It cannot make the model clinically ready or support a major novelty claim by itself. The later clinical stage must supply expert-adjudicated early disease, independent treatment comparisons, valid endpoints and prospective evidence described in [STUDY_DESIGN.md](STUDY_DESIGN.md).

## Completed OSIC frozen-encoder forecasting pilot

On 2026-11-14, actual FVC forecasting heads were trained from the newly acquired OSIC data. This is a public fibrosis-progression experiment, not early-COPD detection or comparative treatment-effect training. The original CT-FM encoder remained completely frozen; all parameters and buffers were checked against its base checkpoint. No language model was updated.

### Cohort, timing and preprocessing

The source contains 176 training patients. Imaging preprocessing accepted 147 and explicitly excluded 29: 18 irregular slice spacings, three duplicate/nonincreasing slice-position cases, three missing orientation/position cases, two missing/varying frame-of-reference cases, one varying pixel spacing, one nonaffine position-drift case, and the patient with the confirmed corrupt JPEG slice. All original files were preserved. Exclusions are recorded in `results/osic_features_20261114/manifest.json`; the resulting cohort is selected by this conservative geometry protocol and is not representative of all source patients.

Each accepted scan was transformed using physical DICOM geometry, per-slice HU scaling and a coarse whole-volume 64-cube SPL representation. Original frozen CT-FM produced a finite 512-D feature vector per patient. This low resolution can erase subtle fibrosis or small lesions; the feature extraction is not a disease-specific validated measurement.

The source has repeated FVC measurements at the same nominal patient/week. Replicates were averaged deterministically, retaining source rows/counts. Baseline age, sex and smoking status agree within those replicate groups. Only 29 source patients had a PFT at/before CT week zero; therefore the prediction landmark is CT time if a prior PFT is available, otherwise the first later PFT. Inputs use that baseline assessment and the already acquired CT. Targets must occur strictly after the landmark. CT-to-landmark lag is explicitly included; this must not be described as CT-time forecasting for delayed-PFT patients.

Predictions are anchored to the actual observed baseline measurement week: `FVC_hat = baseline_FVC + ((target_week - baseline_week)/52) * predicted_annual_change`. For an older pre-CT PFT, a CT-time prediction need not equal that earlier observation. Secondary forecast lead windows are measured from the prediction landmark. No future FVC, Percent, age, smoking information or report text enters baseline features.

The locked hash split contains **89 training / 29 validation / 29 test patients**, with **690 / 227 / 224** strictly future observations. All visits of one patient stay together. The Kaggle demonstration-test images and tables were never read for modeling; their patients overlap training.

### Models and selection

Comparators were persistence (no FVC change), clinical ridge regression, CT+clinical ridge regression, and a CT+clinical neural head. All scalers and PCA16 were fitted only to training patients, with one CT vector per patient. Nine baseline clinical variables plus 16 CT components give 25 neural inputs; the 16-unit Tanh head has **433 trainable parameters**. The encoder has zero trainable parameters.

Ridge alpha was selected from the prespecified `[1,10,100,1000]` grid using validation patient-weighted MAE. The neural head used AdamW, learning rate 0.002, weight decay 0.01, equal total patient loss weights, finite-gradient checks and validation early stopping. It completed **150 updates**, selecting **step 50**. All four head tensors changed and remained finite. `configs/osic_fvc_pilot.json` locks the design; `selection_locked_before_test.json` was written before test metrics were computed.

Validation selected CT+clinical ridge (alpha 10). That selection is preserved despite the clinical-only model having the lowest observed test error.

| Locked test model | Patient-weighted MAE, mL | Patient-weighted RMSE, mL |
| --- | ---: | ---: |
| Persistence | 196.6 | 282.4 |
| Clinical ridge | 182.6 | 261.8 |
| CT+clinical ridge | 190.1 | 278.9 |
| CT+clinical neural head | 191.6 | 279.4 |

The primary CT+clinical-minus-clinical MAE difference is **+7.5 mL**, with a paired patient-bootstrap 95% interval **[-9.6,23.5] mL**. The neural-minus-clinical difference is **+9.0 mL**, interval **[-13.6,30.7] mL**. These small-cohort results do not demonstrate an incremental benefit from the coarse frozen CT features. Bootstrap intervals quantify held-out patient sampling conditional on these fitted models, not calibrated individual forecast uncertainty.

The same locked models were evaluated in prespecified 26–52-week forecast-lead and CT-lag ≤26-week subsets. These are secondary analyses of the same small holdout, not new independent validation. No checkpoint, hyperparameter or model was reselected using test results.

### Artifacts and use

`results/osic_forecast_20261114/` contains the selected neural head, both ridge heads, fitted preprocessing arrays, locked configuration, patient/visit provenance, full predictions, uncertainty results, training log and integrity audit. `scripts/train_osic_forecast.py` reproduces the experiment into a fresh run directory; reusing the same holdout for new tuning must be identified as exploratory.

`scripts/predict_osic_fvc.py` loads only local saved arrays/checkpoints and baseline-only inputs. It supports the validation-selected model and explicit comparator choices. It returns uncalibrated research forecasts; no clinical confidence interval, treatment advice, early diagnosis or digital-twin validation is established.

## Native pretrained-encoder comparison and updating patient trajectories

The expanded experiment tests all six user-supplied models: **NV-Reason-CT, GLINT-CT, DALE-CT-0, the exact DALE-CT-1S release, DALE-CT-2S and RadFinder**. Original CT-FM and a higher-resolution/tiled CT-FM configuration are references. All checkpoints were downloaded at pinned revisions, checked against available provider identifiers and loaded through their actual native APIs. Full parameter/buffer fingerprints were unchanged before and after feature extraction.

### What the improved model does

The system predicts a patient's future measured FVC and estimates an annual slope. A prior slope can come from baseline clinical information or an optional frozen CT feature bank. Its two-variable state—current FVC and annual slope—is revised when a new observed PFT becomes available. Forecasts include model-based observation intervals and an audit of which measurements were available at the requested time. Future measurements are ignored for an earlier as-of forecast. This is a functional trajectory model, not a mechanistic lung twin, treatment-effect simulator or validated COPD detector.

```mermaid
flowchart LR
  C[Baseline clinical assessment] --> P[Prior FVC and annual slope]
  I[CT with native HU and geometry] --> E[Optional frozen pretrained encoder]
  E --> H[Small fitted regression head]
  H --> P
  P --> S[Patient state and uncertainty]
  O[New observed spirometry] --> S
  S --> F[Updated future FVC forecasts and model-based intervals]
```

Native DICOM HU volumes retained their full source resolution and physical affine until each model's published preprocessing. DALE used 32 distinct axial slices with its own HU normalization and input sizes; GLINT and NV used their native 3D processors; RadFinder used its published retrieval/disease embedding route. Global and predeclared spatial summaries were retained. Relative thirds/octants are engineering regions, not anatomical lobe segmentations. CT-FM's new reference used 128-cube physical resampling plus 27 overlapping 64-cube tiles. Different preprocessing/concurrency makes measured extraction times engineering observations rather than a controlled speed comparison.

All eight GPUs performed useful extraction jobs; three DALE models ran concurrently, alongside the 3D encoders and two-GPU tiled CT-FM. Bounded CPU prefetch fed GPU inference. The downstream comparison used 48 CPU workers. The temporary 17.47 GB native NIfTI copies were removed after every feature bank and the diagnostic CT views were saved. Original DICOMs, pretrained checkpoints and feature/provenance files remain intact; the cache can be regenerated by `scripts/osic_native_cache.py`.

### Evaluation protects the earlier test result

The previously viewed 29-patient test partition was **not evaluated again**. This round uses only the other **118 development patients**, with five outer patient folds and three inner folds. Scaling, whitened PCA16, independent clinical/image ridge penalties and candidate selection are fitted inside the relevant training folds. All future visits of a patient remain together. Clinical-only forecasting is a candidate. This is nested internal development evaluation, not an external or previously untouched clinical test.

The 16 global/regional variants address representation and spatial-pooling choices. Candidate-wise results tune penalties internally but choosing the most favorable row of this table is exploratory:

| Frozen bank | Default/native spatial FVC forecast MAE, mL | Global variant MAE, mL |
| --- | ---: | ---: |
| Clinical-only reference | 167.3 | — |
| Original CT-FM 64-cube | 167.2 (global) | — |
| CT-FM 128-cube/tiled | 170.4 | 167.8 |
| DALE-CT-0 | 172.2 | 170.9 |
| DALE-CT-1S | 167.6 | 168.0 |
| DALE-CT-2S | 168.5 | 169.1 |
| NV-Reason vision | 168.3 | 168.9 |
| GLINT | 170.4 | 170.4 |
| RadFinder retrieval+disease | 168.0 | 168.0 (retrieval) |

The complete inner-selected encoder pipeline had outer-fold MAE **175.7 mL**, versus **167.3 mL** for the clinical reference; paired difference **+8.4 mL**, conditional patient-bootstrap interval **[2.9,13.7]**. Thus more encoder choices did not produce demonstrated future-FVC benefit under this protocol. It also illustrates model-selection instability in a small cohort. The final full-development inner search selected **DALE-CT-2S regional**, but that choice is not proof of prognostic superiority. Its optional saved model is retained without rewriting the negative findings. The clinical-only reference is exported separately as the current practical default; this recommendation follows the benchmark and is not a newly independently validated selection rule.

### Updating matters; comparisons use the same future targets

The state model uses a linear Gaussian transition in FVC/slope, with observation noise and population slope variation estimated only from each outer training fold. No treatment inputs or invented counterfactual outcomes are used. Forecast intervals include measurement noise and remain model-based, with no clinical calibration guarantee.

A fixed common-future sensitivity evaluates the same **118 patients and 459 future measurements** after zero, one and two new PFTs. Every target is at least four weeks after the second update and within 52 weeks of the original assessment:

| Available new PFTs | Updated clinical-state MAE, mL | Frozen clinical-prior MAE, mL | Latest-FVC persistence MAE, mL |
| --- | ---: | ---: | ---: |
| 0 | 183.4 | 183.4 | 206.2 |
| 1 | 165.1 | 183.4 | 187.7 |
| 2 | 151.7 | 183.4 | 159.4 |

Two updates reduced MAE by **31.7 mL** versus the frozen prior, conditional bootstrap interval **[-50.1,-13.1]**, or about 17.3%. The difference versus the stronger latest-FVC persistence comparator was **-7.7 mL**, interval **[-21.9,7.6]**; superiority over that comparator is not established. The CT-selected state had MAE 155.7 mL after two updates, without a demonstrated advantage over the updated clinical state.

Clinical-state proper 90% interval score improved from **1179.4 to 1113.7 to 991.5 mL**; lower is better. At two updates, empirical patient-weighted coverage was about **90.0%** with mean interval width about **670 mL**. These are internal observations conditional on fitted folds, not calibrated individual guarantees. Death, transplantation, treatment changes, informative missingness and nonlinear physiological dynamics are not modeled.

### Exploratory diagnostic: function information is not progression information

After the future-forecast comparison, a separate **post hoc** audit asked whether images encode information about baseline measured FVC. FVC and Percent were forbidden as predictor inputs; controls used demographic/timing variables only. The same development patients and patient folds were used. Baseline FVC at the assessment is not necessarily contemporaneous with the older CT.

The control MAE was **598.9 mL**, versus **482.2 mL** for NV-Reason plus those controls, **497.4 mL** for GLINT, and **519.2 mL** for DALE-CT-2S. NV's conditional paired interval for the difference was **[-180.7,-56.0] mL**. This diagnostic suggests a cross-sectional function association; it does not rescue the negative incremental future-FVC endpoint or establish disease-specific severity. Height/body-volume confounding and multiplicity remain unresolved. The analysis and all nine conditions are preserved in `results/encoder_benchmark/cross_sectional_fvc/`.

### Research story and runnable artifacts

A defensible working title is **What does CT add after spirometry? Frozen-encoder benchmarking and updating lung-function forecasts.** The substantive question is which imaging information remains useful after the same functional history is available. Current evidence distinguishes cross-sectional function association from incremental progression information and shows why new PFTs, strong persistence comparators and model-selection uncertainty matter. This is a development-stage result requiring independent replication; the related-work audit documents substantial prior work rather than claiming a first dynamic lung model.

- `results/encoder_benchmark/nested_development/`: locked design, complete OOF predictions, encoder rankings, optional DALE-2S model, matched uncertainty report and PNG/PDF figures.
- `results/encoder_benchmark/clinical_trajectory/`: fitted clinical reference and actual baseline-plus-updates inference example.
- `scripts/predict_lung_trajectory.py`: saved-model, time-correct prediction with audited history and optional encoder features.
- `docs/NOVELTY_MATRIX.md` and `literature/encoder_trajectory_evidence.csv`: primary-source positioning and remaining evidence requirements.

An actual clinical-reference demonstration can be replayed without image features:

```bash
.venv/bin/python scripts/predict_lung_trajectory.py \
  --run-dir results/encoder_benchmark/clinical_trajectory \
  --record-json results/encoder_benchmark/clinical_trajectory/demo_input.json \
  --as-of-week 7 --weeks 33 59 \
  --output results/encoder_benchmark/clinical_trajectory/replayed_example.json
```
