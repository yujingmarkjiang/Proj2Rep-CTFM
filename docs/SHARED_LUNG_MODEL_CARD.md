# Shared Lung v1 research model card

Version: 2026-11-14, development variants v1a/v1b/v1c. Status: the frozen head-only hybrid completed its locked temporal and source-quality stress evaluations. The pipeline is runnable, but incremental predictive benefit from the language model, LoRA or CT was not established. No clinical readiness or state-of-the-art performance is claimed.

## Purpose and bounded outputs

This is one shared pretrained transformer with two supervised task heads. The tasks use separate, unpaired patient cohorts and retain separate meanings:

| Head | Available inputs | Supervised output | Meaning and limits |
| --- | --- | --- | --- |
| Fibrosis/FVC | Baseline measured FVC and percent predicted, age, recorded sex, smoking, measurement/assessment timing, optional frozen CT features | Annual FVC slope in litres/year; future mean is baseline FVC plus slope times years from the actual baseline measurement | Forecast of future measured FVC in the OSIC source cohort; a single linear slope, not generated future anatomy or a learned treatment response |
| COPD-related obstruction | Demographics, smoking, body measures and pre-bronchodilator spirometry; no CT | Binary logit/probability for measured post-bronchodilator FEV1/FVC below 0.70 | Same-assessment physiological obstruction among NHANES adults selected for and completing bronchodilator testing; not a longitudinal outcome or adjudicated clinical COPD diagnosis |

The disease task is specified by the input workflow. Both numeric heads may be returned internally, but only the requested task's output has a defined supervised interpretation. A fibrosis patient's COPD logit and a NHANES participant's fibrosis slope are not validated cross-task predictions.

The broader study concerns calibrated monitoring and incremental information from CT and functional history. The current learned fibrosis head estimates a baseline slope. Any separate state-space assimilation of new PFTs is a distinct downstream component and must be evaluated as such. The model does not estimate causal treatment benefit, predict death/transplantation, or diagnose early disease from an image.

## Architecture and fine-tuning

The language backbone is the locally pinned **Qwen3-1.7B**, a general pretrained language model. It is used as a transformer encoder of structured clinical text and CT prefixes, with the last visible token's hidden state feeding the numeric heads. The pretrained language weights remain frozen; adapter variants train low-rank adapters in attention query/value projections. Current defaults use LoRA rank 8, alpha 16 and dropout 0.05. A head-only control freezes the adapters as well. This is adaptation of an existing pretrained model with small task modules, not training a new foundation model.

The image pathway reuses frozen native **NV-Reason-CT** vision features. A scan supplies nine 2560-dimensional pooled tokens: a global token plus eight spatial-region tokens. These regions are not radiologist-adjudicated disease segments or explanations. A learned LayerNorm/linear/GELU projector maps them into the Qwen embedding width. A learned nine-token missing-CT prefix supplies the explicit alternative when imaging is absent. Training also drops imaging for a prespecified fraction of available-image examples to exercise this path.

Eligible trainable modules are LoRA weights, the projector, missing-CT prefix and two small LayerNorm/MLP heads; the head-only control updates the task modules while keeping LoRA fixed. The effective run configuration and integrity receipt distinguish these variants. CT features are detached from autograd; the NV-Reason encoder is not updated. The shared model does not use the full original NV-Reason language model for its numeric decisions. It also does not fine-tune GLINT, DALE or RadFinder in this run; those remain separately benchmarked comparators.

The v1a/v1b development variants learn the numeric outputs directly. The **v1c candidate is a clinically anchored hybrid**: a fixed clinical FVC ridge predictor supplies the initial slope, and a fixed clinical logistic predictor supplies the obstruction logit. These priors use the 65 fibrosis and 253 obstruction fitting patients, with their regularization selected on the corresponding validation partitions. The Qwen/CT task heads learn residual corrections:

`FVC_slope = fixed_clinical_slope + learned_FVC_residual`

`obstruction_probability = sigmoid(fixed_clinical_logit + learned_logit_residual)`

Residual output layers start at zero, making the numerical priors the epoch-zero comparator up to numerical precision. Epoch zero is eligible for selection; no change is preferred when later checkpoints fail the common validation criterion. The exact prior parameters and source hashes are embedded in `clinical_priors.json` within the checkpoint, so deployment must use those fitted numbers rather than refit priors or accept user-supplied offsets. This hybrid includes conventional clinical models explicitly. Any incremental value from the language model, LoRA or CT must be demonstrated against the same frozen priors and the CT-missing ablation. A nonzero residual or the presence of a language model is not evidence of improvement.

The final selection is **`shared_lung_v1c_headonly/best`**, epoch 5 from a 25-epoch run, with **1,148,546 trainable task parameters**. Qwen, its adapters and the original CT encoder remain frozen in this selected variant. Under one common validation criterion, its score was 0.807315 versus 0.807333 for the residual LoRA variant. This negligible development difference does not establish a benefit from freezing or updating adapters; it supports retaining the simpler fitted variant. Cross-variant selection receipt.

Inference consumes a fixed clinical prompt and optional verified feature file. It does not read outcome fields, post-bronchodilator measurements, source IDs, partition labels or future FVC values into the prompt. Numeric predictions come from supervised scalar heads, not free-form medical text generation. Any language explanation must summarize verified measurements and model outputs rather than invent a diagnosis or an explanation of what the CT depicts.

Implementation: [shared model](../src/lungct/shared_llm.py), [trainer](../scripts/train_shared_llm.py), [input preparation](../scripts/prepare_shared_lung.py), [selected configuration](../configs/shared_lung_v1c_headonly.json), selected run receipt. The selected run receipt is authoritative for effective hyperparameters, trainable parameter counts, optimizer updates, checkpoint choice and weight-integrity checks.

## Data and partitions

OSIC fibrosis and NHANES obstruction records are unpaired: no patient has been fabricated by combining one source's CT with another source's spirometry. NHANES provides no CT for this model. Shared optimization on both sources does not establish multimodal COPD performance or transfer benefit.

| Source/task | Fitting | Validation selection | Calibration | New evaluation group |
| --- | --- | --- | --- | --- |
| OSIC fibrosis | 65 patients | 29 patients | 24 patients, withheld from this run's fitting/checkpoint selection | 29 original imaging-QC exclusions, evaluated through the clinical-only path |
| NHANES obstruction | 253 adults from 2007–2008 | 233 adults from 2009–2010 | No post-hoc probability calibration applied | 171 adults from 2011–2012, evaluated once after lock |

The 118 imaging-eligible OSIC development patients have prior encoder/trajectory benchmark exposure. Their new 65/29/24 partition is disjoint for this fine-tuning run, but does not erase prior research exposure or create a new untouched external cohort. Another 29 imaging-eligible patients were evaluated in the earlier pilot and are excluded from the present shared-model study. The 29 source-quality exclusions come from the same original OSIC source population; they test a defined quality-selection shift, not independent-site or external clinical generalization. Original corrupt/irregular raw images are preserved and are not silently repaired for this evaluation.

OSIC targets are observed visits strictly after the assessment, through 52 weeks after it. Forecast time is anchored at the actual baseline PFT week. When the first available PFT follows the CT, this is a forecast at the later clinical assessment using a prior CT; it is not a CT-time forecast. Duplicate same-week PFT handling and source timing follow the existing audited cohort preparation.

NHANES eligibility is ages 40–79, selected bronchodilator testing, complete pre/post examinations, finite plausible volumes and A/B FEV1/FVC-volume quality grades in both examinations. The target uses **post** values; predictor text uses only **pre** values and baseline covariates. Unobserved or incomplete post-testing is excluded, never labeled negative. Bronchodilator selection and completion depend on baseline physiology and safety criteria, so verification and completion bias persist. MEC weights and survey-design variables are retained for descriptive sensitivity analyses; they do not correct that bias or make this cohort's weighted prevalence a population COPD estimate.

Provenance: shared cohort protocol, NHANES manifest, source-data validation, NV-Reason features.

## Optimization and completed evaluation

The trainer balances disease tasks within each batch and oversamples the smaller fibrosis fitting cohort. Repeated sampling does not create additional independent patients. It averages squared FVC prediction error across a patient's observed visits before averaging patients, then combines normalized FVC mean squared error and obstruction binary cross-entropy with equal task weights. The first development run used a 1000 mL FVC scale and unscaled cross-entropy. The subsequent development configuration uses the equal-patient training-only persistence RMSE, floored at 25 mL, as the FVC scale, and divides cross-entropy by `ln(2)`. Task modules may use a larger learning rate than LoRA. The run's locked configuration and fitted-loss-scale receipt define the actual objective.

The common checkpoint is selected by the declared joint validation score, optionally with validation-based patience stopping. This can trade performance between tasks; report both rather than only the joint score. Scores computed under different task normalizations cannot rank development versions directly. Any cross-version selection must compare the separate task metrics or recompute one common criterion on the existing validation predictions before evaluation outcomes are opened. Repeated development comparisons on the same validation patients can overfit that selection set; they do not provide independent confirmation. See [the subsequent development configuration](../configs/shared_lung_v1b.json).

The selected checkpoint, calibration and thresholds were frozen before generating evaluation predictions. The default COPD baseline script used only training/validation records; its separate one-pass test mode verified the exact frozen-selection hash in the joint lock. Comparisons used the same target patients/visits and information time. The final artifact audit passed checkpoint/source hashes, disjoint partitions, target timing, exact stress-group membership and unchanged test thresholds, with no test refitting.

Required controls include persistence and conventional clinical longitudinal forecasts for FVC, and the pre-bronchodilator ratio, ratio-only logistic regression, full clinical logistic regression and conservative boosting for obstruction. Separate-task adapter training is an important future ablation: shared weights do not prove useful cross-disease transfer. The earlier frozen-encoder benchmark found no reliable incremental future-FVC benefit from CT, and that negative result remains part of the evidence.

| Result | Observed value and scope |
| --- | --- |
| Fibrosis validation | 29 patients/206 future observations; selected hybrid MAE 167.49 mL, RMSE 242.75 mL; development results used in selection |
| Fibrosis source-quality stress | 29 patients/197 future observations, clinical-only path; hybrid MAE 131.42 mL, clinical ridge 132.89 mL, persistence 157.56 mL |
| Hybrid minus clinical-ridge stress MAE | −1.46 mL; paired conditional patient-bootstrap 95% CI −3.13 to +0.42 mL; no established gain |
| FVC calibration | 24 reserved patients; nominal 90% patient-maximum band uses the 23rd order statistic |
| Stress interval width/coverage | Hybrid width 1703.04 mL; all 29 patients' observed trajectories covered. The wide bands and shifted same-source group do not establish clinically useful or shift-guaranteed uncertainty |
| Obstruction validation | 233 adults; AUROC 0.9161, Brier 0.1140, log loss 0.3511; selection evidence |
| Obstruction temporal test | 171 adults, 89 positive labels; AUROC 0.8876 (patient-bootstrap 95% CI 0.8350–0.9317), AUPRC 0.9089, Brier 0.1404 (0.1076–0.1767), log loss 0.4214 |
| Temporal threshold performance | At probability 0.5: sensitivity 0.8090, specificity 0.7805, balanced accuracy 0.7947 within the verified subgroup |
| Incremental benefit from CT and shared versus separate training | Not established |
| External sites, prospective utility and patient outcomes | Not evaluated |

On the temporal test, the hybrid and its clinical logistic prior had identical AUROC/rankings and threshold classifications. The hybrid-minus-clinical Brier difference was +0.00000247 (95% CI −0.00000238 to +0.00000715), and log-loss difference +0.00000791 (−0.00000548 to +0.00002096). These tiny changes do not establish an incremental benefit. The paired AUROC interval is effectively zero because rankings were identical on this fixed cohort, not because population generalization is certain. Absolute performance intervals above remain substantial. The conservative boosting control had AUROC 0.8923 and Brier 0.1332; the selected hybrid is not established as the best practical predictor.

Bootstrap intervals use 2000 paired patient resamples with fitted predictions fixed; they do not repeat model selection or estimate NHANES complex-survey variance. MEC-weighted descriptive sensitivity metrics are reported separately and do not remove verification bias. Brier/log loss assess probability performance; no post-hoc calibrated probability claim follows from them alone.

Results: locked evaluation, paired COPD comparison and absolute intervals, conventional temporal-test controls, training figure, temporal discrimination/reliability figure, source-quality stress figure. Earlier negative frozen-encoder findings remain unchanged.

## Runnable inference and execution evidence

The CLI rebuilds prompts from allowed fields, discards supplied outcomes/free text/prior offsets, selects only the requested task's output and verifies that uncertainty artifacts match the checkpoint. Its default checkpoint comes from the frozen model-selection receipt. Completed target-free GPU demos are saved for fibrosis and obstruction. Choose new output paths when rerunning:

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python scripts/predict_shared_lung.py \
  --record-json results/shared_lung_v1/demos/fibrosis_input.json \
  --output /tmp/fibrosis_research_prediction.json --device cuda:0
```

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python scripts/predict_shared_lung.py \
  --record-json results/shared_lung_v1/demos/copd_input.json \
  --output /tmp/copd_research_prediction.json --device cuda:0
```

Training used eight GPUs with BF16/SDPA, cached inputs and eight CPU threads per rank (64 across ranks). GPU execution verifies numerical/software operation, not clinical utility. All 232 project tests passed; the test log and artifact audit record the checks. Original datasets and pretrained/fitted weights remain retained.

## Uncertainty, decision displays and limitations

Patient-level split-conformal calibration can produce simultaneous bands for a declared set of observed future visits, using a maximum-error score per calibration patient. It requires appropriate patient/visit-set exchangeability and separation of calibration from fitting/selection. The deliberately shifted source-quality group does not inherit an automatic coverage guarantee. Prior OSIC research exposure and small calibration size are additional qualifications. A band at observed visits does not establish coverage over all unobserved times or future settings.

An optional threshold display concerns a single future measured FVC at least 10% below a named reference measurement. A Gaussian threshold probability is explicitly uncalibrated until separately tested; conformal FVC bands do not calibrate that probability. This endpoint is not the ATS/ERS/JRS/ALAT PPF definition, which requires multiple clinical domains in fibrotic ILD other than IPF. The tool must not label an isolated FVC threshold “PPF diagnosis.” [Clinical endpoint protocol and sources](STUDY_DESIGN.md#fibrosis-monitoring-estimands-and-clinical-meaning).

Research features may show a measurement/forecast timeline, missing-image status, the age of the latest CT/PFT, interval relation to a decline threshold and a provenance report. A hypothetical reduction in uncertainty after another PFT is an information calculation, not evidence that the proposed appointment improves outcomes or justifies delaying care. Missing death/transplantation and informative follow-up prevent survival or treatment-policy claims from OSIC.

The linear FVC head has no intrinsic physiological constraint on distant extrapolation. Flag nonfinite or nonpositive predictions and do not silently clip them to make performance appear plausible. Evaluate only declared populations/horizons; consider acquisition and clinical covariate shift, measurement error, subgroup sample sizes and unequal follow-up. No guarantee of absence of foundation-model pretraining overlap has been established. Any future external cohort needs patient-level overlap checks, locked software and an audit of eligible targets and predictor timing.

Upstream checkpoint and dataset terms still apply. This local research adaptation does not grant new rights to redistribute raw images, weights or data. Consult the preserved source/license records before sharing. Clinical generalization must be measured in appropriate independent cohorts; model size, current methods and successful GPU training are not substitutes for that evidence.
