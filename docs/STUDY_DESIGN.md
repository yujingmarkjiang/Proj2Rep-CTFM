# Study design: early lung disease and treatment benefit

Version: 2026-11-14. Status: protocol proposal; no trained clinical model or prospective validation is claimed.

## Recommended lead

**A CT phenotype of early fibrotic lung disease that predicts differential treatment benefit beyond baseline progression risk.**

Choose one confirmed ILD diagnosis and one defined treatment comparison for the first efficacy study. IPF with a defined antifibrotic comparison is the default proposal; a systemic-sclerosis ILD cohort with suitable randomized treatment data could replace it before the protocol is locked. Do not pool IPF, inflammatory CTD-ILD, incidental interstitial abnormalities, and severe asthma into one treatment-response label.

The proposed scientific contribution is a reproducible imaging phenotype that modifies the effect of a specific treatment after accounting for the benefit expected from baseline risk. Whether such a phenotype exists is a falsifiable hypothesis. This is not a claim to be the first CT prognostic model, reversibility predictor, molecular imaging phenotype, or lung digital twin. These all have published precedents in the novelty matrix.

The user reports broad access to treatment-validation data. No patient counts, trial identifiers, randomization, drug comparisons, longitudinal completeness, or independent sites have yet been verified. Those facts determine whether the lead study is feasible. Public image downloads do not supply the missing comparative treatment evidence.

## Ranked alternatives

| Priority | Clinical question | Required distinctive evidence | Main reason to reject or defer |
| --- | --- | --- | --- |
| 1: fibrotic ILD | Among patients with early clinically confirmed ILD, does pretreatment CT identify differential benefit from one defined therapy? | Locked phenotype-by-treatment interaction in an independent comparative cohort; stronger if randomized; incremental value beyond risk and fibrosis burden | Only treated outcomes available, few outcome events or little treatment overlap, effect explained entirely by severity |
| 2: airway disease | Does a regional mucus/small-airway phenotype identify differential functional or exacerbation benefit from a defined inhaled therapy or biologic? | Treatment comparison plus improvement beyond spirometry, symptoms, eosinophils/FeNO where relevant, and conventional mucus/air-trapping measures | Existing single-scan fSAD and VESTIGE studies are close competitors; severe biologic-treated asthma is not itself an early-diagnosis cohort |
| 3: early NSCLC surgery | Does regional lung reserve predict the functional trade-off of a defined limited resection versus lobectomy while preserving oncological outcomes? | Pretreatment CT, exact resection anatomy, postoperative PFTs, recurrence, appropriate comparison, and external validation | Strong confounding by procedure selection; anatomical reconstruction alone has extensive precedent; oncological follow-up may be inadequate |

Promote an alternative if its comparative treatment data are substantially stronger. Dataset quality should outweigh an attractive disease label.

## Intended clinical use

The initial tool is clinician-facing decision support at two separate points in care:

1. On routine clinically acquired chest CT, flag possible early fibrotic lung disease for appropriate clinical evaluation. It does not establish a final ILD diagnosis or treatment eligibility.
2. After clinical confirmation of the target diagnosis and eligibility for the studied treatment, display calibrated expected lung-function trajectories and uncertainty for the studied comparison.

An incidental interstitial lung abnormality is not equivalent to treatment-eligible ILD. A positive image score must never become an automatic antifibrotic recommendation. Counterfactual trajectories should be suppressed when the patient falls outside validated eligibility, acquisition, treatment, or covariate-support boundaries.

For the treatment study, define an early-disease stratum before outcome analysis using independently specified clinical eligibility, symptom/function criteria and adjudicated disease extent. Report continuous baseline extent and FVC rather than selecting an outcome-optimized definition of early disease. If a pragmatic cutoff is chosen, clinicians must justify and lock it before evaluation; no universal cutoff is assumed here.

## Three distinct cohorts

### A. Early detection and referral

Consecutive or population-based adults undergoing routine chest CT, including mild abnormalities, emphysema, dependent changes, infection, edema, aspiration, other ILD patterns, and appropriate controls. An expert panel uses the clinical record and prespecified criteria to determine early fibrotic ILD/ILA categories, blinded to the index model. Adjudication may require follow-up, but follow-up images are never index-model inputs.

Measure sensitivity, specificity, PPV and referral workload at a locked threshold. Use realistic prevalence; a balanced severe-disease-versus-healthy set is insufficient. Randomly verify a suitable sample of model-negative scans as well as positive scans to limit verification bias. The detection result does not validate treatment benefit.

### B. Longitudinal disease course

Patients with confirmed target ILD, pretreatment/standard-care baseline CT, repeated PFTs and appropriately timed follow-up. This cohort supports prognostic modeling and defines baseline risk. Treatment exposure is time-varying; treated follow-up is not mislabeled as untreated natural history. Do not manufacture an untreated control by simply removing patients who initiated treatment, because initiation can depend on worsening disease.

### C. Comparative treatment effect

Prefer individual-level data from a randomized trial with usable pretreatment CT and repeated FVC in both arms. The treatment contrast must be precise: drug, dose/strategy, comparator and background therapy. An independent randomized comparison is the strongest validation cohort. A new-drug-versus-placebo trial on stable background treatment is not a trial of stopping that background treatment.

If only observational data are available, specify a target trial before modeling: eligibility, time zero, assigned strategies, initiation/grace period, follow-up, outcome, causal contrast and analysis. Align CT and baseline covariates before treatment; avoid immortal time, prevalent-user bias and post-treatment adjustment. Use an active comparator where clinically appropriate, verify overlap and confounder completeness, and report that unmeasured confounding remains unresolved. An observational association alone should not support automatic treatment selection.

All cohorts need patient-level linkage checks. All reconstructions, respiratory phases and visits from a person stay in one partition. Hold out complete sites, trials or future enrollment periods. Audit foundation-model pretraining overlap; NLST or CT-RATE patients used during pretraining cannot be presented as untouched external evaluation without qualification.

## Primary endpoint and hypothesis

**Primary clinical endpoint:** annualized change in FVC over 52 weeks, in mL/year, measured from standardized repeated PFTs.

**Primary scientific test:** does a single continuously valued, locked CT phenotype modify the treatment effect on FVC slope in the independent comparative treatment cohort, beyond a prespecified model of baseline risk and conventional disease burden?

For treatment A versus B, define predicted benefit as the expected FVC change under A minus that under B, so a larger positive value means greater preservation of FVC. This is a conditional average treatment-effect prediction, not an observable individual treatment effect.

Use one primary score and one primary interaction test. The model and its direction, transformation, all covariates and the statistical analysis plan are locked before opening validation outcomes. Risk-only benefit and imaging-specific effect modification are separate claims: high-risk people can have larger absolute benefit even when relative or continuous-scale treatment effects are otherwise constant.

The baseline model includes age, sex, disease duration, smoking/exposures where relevant, baseline FVC, DLCO, prior FVC slope if available at decision time, disease subtype, background therapy, visual CT pattern and quantitative fibrosis/lung volumes. Add the independently developed baseline-risk score and its treatment interaction before testing the CT score interaction. Use prespecified nonlinear terms where needed. Report the score interaction's effect size and confidence interval, not only its P value or subgroup differences.

Repeated-measure uncertainty and clustering belong in the model. Death and transplantation are intercurrent events, not ordinary missing FVC. Prespecify a joint longitudinal-event analysis and sensitivity analyses before fitting the benefit model; never restrict the causal claim to complete-case survivors or impute a physiological FVC after death. If the joint-model estimand is unsuitable for the actual trial, revise the estimand before locking the protocol and clearly document its assumptions. Describe lung-function effects and survival effects separately; preserved FVC does not by itself prove survival benefit.

Secondary outcomes include calibration of arm-specific FVC trajectories, functional/quality-of-life outcomes, clinical deterioration, death/transplantation, adjudicated imaging progression, treatment discontinuation/adverse events and referral outcomes. Endpoint definitions, multiplicity and follow-up windows are prespecified for the actual dataset.

## Model design

Start with an accessible pretrained 3D CT encoder. Compare frozen features, parameter-efficient adaptation and full fine-tuning; do not assume the largest network wins. Retain CT density calibration, voxel spacing, acquisition metadata and a predeclared intensity representation. Use patient-level regional/lobar embeddings with a small clinical fusion module. The conventional CT measurements are explicit baselines as well as optional interpretable model inputs.

Train separate outputs for disease evidence, prognostic trajectory and treatment-conditioned trajectory. A detection score is not automatically a response score. Conditional treatment modeling only uses covariates known at the corresponding decision time. Do not use post-treatment CT as an input to a pretreatment prediction task.

Learn acquisition stability from true repeated scans/reconstructions, then verify that relevant pathology and small lesions remain detectable. Improvement in pixel similarity is insufficient evidence that a harmonizer preserves clinical signal. A model should be allowed to return 'insufficient image quality' or 'outside validated population'. Uncertainty estimates require held-out calibration and coverage checks, including subgroup checks; an uncertainty method's name is not evidence of reliability.

Public RIDER repeat scans are useful for initial nuisance tests but mostly represent lung-cancer scans. Their repeatability does not establish repeatability of a fibrosis biomarker. Obtain disease-specific repeatability or reconstruction-pair validation when feasible. Serial clinical scans are not equivalent to same-day repeat scans because disease can genuinely change.

## Required comparators and ablations

1. Clinical variables alone; independently fitted conventional prognosis model; relevant established clinical score.
2. Quantitative fibrosis extent, lung volume, vascular/airway measures, visual pattern and lobar distribution. Include a CALIPER-style vessel-related-structure/risk-enrichment comparator when the measurement is available; the 2018 CALIPER study already investigated antifibrotic-associated outcomes in an imaging-selected high-risk subgroup. Reproduce published approaches when code/weights and licensing permit.
3. Conventional radiomics with fully nested feature selection; regional versus whole-lung imaging.
4. Risk-only treatment-benefit model; treatment-by-baseline-risk terms; low-dimensional standard treatment-effect model.
5. Frozen foundation features versus adapted features; equal-budget non-foundation 3D baseline.
6. CT-only, clinical-only and combined model; acquisition metadata-only negative control.
7. With/without repeatability objective; evaluate unseen scanners, kernels and acquisition ranges.
8. Single baseline versus longitudinal updating, compared with a baseline-only model at the same prediction landmark and using only information available then.

Compare against radiologists/clinical teams at the actual intended decision, with adjudication blinded to model outputs. A reader study can support usability and decision consistency, but cannot by itself establish improved patient outcomes.

## Biological anchor for a stronger Nature Communications submission

The major hypothesis is that some pretreatment CT features reflect a treatment-relevant tissue state rather than accumulated damage alone. Treat this as a hypothesis, not an interpretation guaranteed by attention maps. Existing qRISSc work already connected CT radiomics to experimental molecular fibrosis, so biological correlation alone is not the novelty.

If matched samples exist, test prespecified associations with independent circulating markers, clinically obtained tissue/pathology, or regional molecular measurements. Register sampled regions to CT only where anatomical correspondence is defensible and quantify registration uncertainty. Separate biopsy-selected advanced disease from the early-detection population. Do not obtain invasive samples solely to make a model appear interpretable without a clinically justified protocol. No tissue/omics dataset is currently verified in this workspace.

The strongest result would triangulate technical stability, a biological state linked to the treatment mechanism, and randomized effect modification in an independent cohort. Failure to validate the mechanism should narrow the claim to an imaging biomarker.

## Dynamic model / digital twin extension

Only add this claim after baseline prediction is established. Update a patient-specific latent state using new PFTs and clinically acquired scans at prespecified landmarks. Validate next-interval trajectories against held-out observed data and compare with a model using the same longitudinal inputs without a mechanistic component. A generated future CT should be evaluated for quantitative disease/location accuracy and downstream physiological consistency, not only visual realism.

A model can be calibrated to observed trajectories under treatments represented in its data. Simulating a new drug, stopping an effective therapy or treating incidental ILA is an unsupported extrapolation. Label unobserved counterfactuals as model estimates and do not present them as an individual patient's verified alternative future.

## Go/no-go gates

| Gate | Evidence needed before proceeding | Consequence of failure |
| --- | --- | --- |
| Data | Audited cohort contract, valid treatment comparison, sufficient PFT follow-up, independent validation, usable CT; verified consent/access | Pivot to a stronger cohort or a prognosis/referral study; do not imply treatment selection |
| Measurement | True repeat/reconstruction stability; disease-signal preservation; separate acquisition and pathology effects | Repair preprocessing; narrow acquisition eligibility |
| Early detection | Useful sensitivity/PPV and referral burden in consecutive realistic-spectrum external data | Revise intended use; do not claim population screening readiness |
| Prognosis | Incremental calibrated performance beyond conventional burden/PFT models in held-out data | Reduce model complexity or abandon proposed contribution |
| Treatment | Prespecified interaction and calibrated treatment contrasts that replicate, with adequate overlap and uncertainty | Report negative HTE finding; no response-guidance claim; do not rescue it with outcome-selected subgroups |
| Clinical use | Locked software, silent prospective performance, workflow evaluation and evidence for the intended decision | Remain research-only; do not equate a checkpoint download with readiness |

Thresholds for usefulness must be chosen with clinicians and stakeholders before evaluation, based on treatment harms, referral capacity and the actual decision. They are not filled with invented target AUCs or arbitrary treatment-effect cutoffs.

## Sample-size planning

Prepare an inventory with independent patients, treatment-arm sizes, repeated PFT counts, FVC variability, follow-up completeness, death/transplantation and site/scanner distributions. Simulate power and precision for the single primary interaction under realistic measurement error, score distributions, allocation ratios and missingness. Treatment interaction usually needs more information than a main treatment effect. Use learning curves and effective model complexity to choose adaptation size.

External validation is sized for confidence-interval precision and calibration, not merely an arbitrary percentage split. Repeated CT slices or six reconstructions of one patient do not increase the number of independent treatment-effect observations. A small randomized validation subset may be valuable but cannot validate a very flexible individualized policy on its own. If precision is inadequate, validate a low-dimensional locked score before attempting a full counterfactual network.

## Proposed main figures

1. Cohort flow, treatment decision, causal timeline and partition/provenance map.
2. Model, acquisition stability and preservation of subtle disease signal.
3. External early-detection performance across mild disease, mimics, prevalence and referral workload.
4. External FVC prognosis and arm-specific trajectory calibration against clinical and quantitative-CT baselines.
5. Prespecified treatment-effect modification, comparison with risk-only benefit and calibration of treatment effects in locked score strata.
6. Independent biological validation and/or prospective silent/workflow evidence, with failure and abstention analysis.

Use a digital-twin figure only if longitudinal forecasts and the incremental value of state updating have actually been validated. If biological and prospective evidence cannot fit one paper, choose the evidence that supports its primary claim rather than overloading the manuscript.

## Publication positioning and present limits

Nature Communications would be a plausible target if the imaging phenotype reveals a reproducible treatment-relevant biological finding with strong independent evidence. npj Digital Medicine would be a plausible target for rigorous clinically useful prediction and real workflow evaluation. Neither journal target is an acceptance prediction.

At present this is a study design, not a new result. Treatment data have not been inspected, sample size is not known, the primary phenotype is not learned, and clinical readiness is not established. A broad literature search cannot prove that no similar unpublished or in-press work exists. Re-run the novelty search at protocol lock and submission.

Key sources and competing work are linked in NOVELTY_MATRIX.md and the evidence table.

## Implementable extension: two distinct disease studies

Added 2026-11-14, following the user's choice to pursue both fibrosis and COPD. The treatment-effect protocol above remains a separate proposal requiring comparative treatment data. The immediate implementation uses the acquired OSIC cohort for research monitoring and public NHANES for a narrower COPD-related physiological task. The two studies have separate labels, disease heads and evaluations within a shared pretrained model. Sharing an image encoder or language-model backbone does not make FVC-trained fibrosis predictions valid for COPD, FEV1 decline or exacerbations.

| Study | Intended decision | Physiological target | Current feasibility |
| --- | --- | --- | --- |
| Fibrotic lung disease monitoring | At an assessment with known spirometry and an available prior CT, estimate future measured FVC and identify uncertain or potentially declining trajectories for review | Future FVC in mL; exploratory relative FVC decline at a prespecified observed follow-up visit | OSIC available; internal development and source-quality stress evaluation feasible |
| COPD-related physiological assessment; later progression extension | Initially estimate measured post-bronchodilator obstruction among adults already selected for bronchodilator testing; ultimately evaluate case finding/progression in a suitable cohort | Current measured post-bronchodilator FEV1/FVC initially; future FEV1 and exacerbations require new data | Public NHANES acquired for the first task; matched CT and longitudinal COPD outcomes remain unacquired |

These are decision-support research questions. A prediction of decline does not establish a diagnosis, prescribe treatment, or show that changing a visit schedule improves outcomes.

The requested shared architecture reuses a pretrained language-model backbone for clinical text, a frozen pretrained CT encoder when images exist, and small disease-specific outputs. Fine-tune adapters/heads rather than train a foundation model from scratch. Use an explicit missing-image mask for NHANES; never construct fictional paired CT/clinical patients across datasets. Mask losses for unobserved targets, fit preprocessing only on development data, and calibrate/evaluate each head separately. The language model may encode measured clinical history and produce structured predictions; any text explanation must remain tied to verified fields. Shared parameters alone do not demonstrate transferable clinical reasoning or improved performance: compare each task with strong disease-specific conventional models and a separate-task adaptation to detect harmful transfer.

The later v1c development candidate anchors these outputs to the training-fitted clinical ridge slope and clinical logistic logit, with zero-initialized learned residual heads. It is therefore a hybrid numerical-plus-language model. Keep the exact priors fixed, embed their coefficients/provenance in the checkpoint, and let the baseline-equivalent epoch zero remain eligible for validation selection. Test incremental residual/CT benefit directly; do not attribute the entire hybrid prediction to a language model or assume that adapter updates improve it. [Shared model card](SHARED_LUNG_MODEL_CARD.md).

### Fibrosis monitoring estimands and clinical meaning

The primary development comparison is patient-weighted error in future measured FVC over the same observed target visits, with prediction leads of 4–52 weeks. Compare population/history models with latest-measurement persistence and the existing clinical trajectory model. Show uncertainty, incremental image value and failure rates alongside accuracy. Preserve the prior negative encoder result: association with current measured function does not establish incremental prediction of future decline.

An exploratory clinically relevant binary endpoint is a relative decline of at least 10% from the latest measured FVC available at the prediction landmark: `future_FVC_mL <= 0.90 * reference_FVC_mL`. Use a single observed visit 26–52 weeks after each prespecified landmark, selecting the visit closest to 52 weeks and the earlier visit for a tie. Publish the actual lead-time distribution. Patients with no visit in the window have unknown labels; they are not stable controls. Score each forecast at that visit's actual time. Do not interpolate outcomes to create a measured week-52 label, mix different horizons without reporting them, or call a marginal threshold-crossing probability a first-passage event probability. Count patients and positive/negative outcomes before interpreting discrimination or fitting a flexible risk model. This is a retrospective research endpoint specification, not a clinician-selected action threshold.

A relative 10% FVC decline has prognostic precedent in fibrotic ILD, but is different from the ATS/ERS/JRS/ALAT PPF definition. That definition concerns fibrotic ILD **other than IPF**, requires at least two of worsening symptoms, physiological deterioration and radiological progression within one year, excludes alternative explanations, and uses an absolute fall of at least 5 percentage points in predicted FVC or 10 percentage points in predicted DLCO for physiology. OSIC's isolated FVC trajectory cannot supply the missing criteria. Label the output “relative FVC decline risk,” never “PPF diagnosis.” [Official 2022 guideline](https://pmc.ncbi.nlm.nih.gov/articles/PMC9851481/); [INPULSIS/INBUILD prognostic analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC9306931/).

Continuous predictions remain primary because threshold labels discard information and can be sensitive to spirometry variability. Where quality flags are unavailable, disclose that limitation. Do not interpret an observed low FVC as confirmed irreversible deterioration. The current release lacks verified symptoms, serial adjudicated radiological progression, DLCO, antifibrotic timing, mortality and transplantation outcomes. It cannot support PPF adjudication, a treatment-policy comparison, survival prediction or a composite decline/death endpoint.

### Training and uncertainty comparisons

Use methods appropriate to the number of independent patients. A contemporary comparison should include a random-intercept/random-slope longitudinal mixed model; a continuous-time population-plus-patient Gaussian-process or state-space model that accepts irregularly timed measurements; the current clinical trajectory model; and latest-FVC persistence. Fit population parameters on training patients and update a new patient's state only from measurements available by the assessment time. A low-dimensional image residual or shrinkage gate can be added as an optional candidate, with the clinical/history path always available when image quality fails. Select whether CT is used inside the training/selection folds, rather than selecting subgroups after seeing their errors.

Adaptive population/individual shrinkage is a current methodological precedent, rather than evidence that the published brain-trajectory model already works in lungs. [ICLR 2025 primary method](https://proceedings.iclr.cc/paper_files/paper/2025/hash/31994923f58ae5b2d661b300bd439107-Abstract-Conference.html). For uncertainty, a relevant contemporary comparator uses one patient-level maximum standardized error across that patient's observed forecast visits to calibrate a trajectory band. This avoids treating repeated FVC rows as independent calibration people. [NeurIPS 2025 primary method](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a80ed64454caa59cb1a3a6e979306412-Abstract-Conference.html).

Reserve complete calibration patients within each outer training fold; keep them out of fitting and hyperparameter selection. Fit the predictor before calibrating it and do not refit it on calibration outcomes while retaining a split-conformal coverage claim. Report the calibration patient count and finite-sample quantile. Distinguish marginal visit coverage from simultaneous coverage over a patient's evaluated observed visits, and from an unobserved continuous trajectory. Guarantees require suitable exchangeability and matching sampling of patients, visit sets and landmarks. They do not automatically survive scanner/site shift, informative missing follow-up or clinical deployment. Probability calibration for a binary decline endpoint is a separate task; conformal FVC intervals do not validate a numerical event probability. [Hierarchical-data conformal methods](https://arxiv.org/abs/2306.06342).

### Validation partitions and the source-quality stress cohort

The existing 118 development patients remain the only source of parameter fitting, model selection and calibration. Earlier 29 held-out imaging-eligible patients have already been inspected and are not a new untouched test set. Keep their historical results intact.

For the shared language-model fine-tuning run, partition these 118 development patients into 65 fitting, 29 validation and 24 calibration patients before optimization. Calibration patients stay out of this run's fitting and checkpoint selection. The complete development cohort has already contributed to earlier encoder/trajectory research, so this partition does not erase that history or create a new independent external cohort. Record the precise patient lists and checkpoint/protocol hashes and retain that qualification when discussing conformal coverage.

Before evaluating new outcome metrics, define an additional internal source-quality stress group as the 29 original OSIC patients excluded by the existing imaging QC rules: irregular spacing (18), duplicate positions (3), absent orientation/position (3), absent or inconsistent frame metadata (2), pixel-spacing inconsistency (1), nonaffine drift (1), and the source-corrupt slice patient (1). Preserve the original exclusion manifest and source data; no new outcome-selected membership rule. These patients were excluded from prior model fitting and forecast metric evaluation. Freeze the new model, calibration, endpoint definitions and evaluation settings on development patients, record artifact hashes, then evaluate this group once without outcome-driven tuning. A clinical-only fallback can be evaluated for all 29 without reconstructing questionable CT volumes. Any imaging recovery is a separate audited preprocessing experiment.

This evaluates robustness to a defined source-quality selection mechanism in the **same OSIC source cohort**. It is not external, site-held-out, prospective or clinical validation. Report cohort differences and missing follow-up, and show the quality-failure group separately. Clinical inference can accept records from the 176-patient source population without requiring CT; that capability does not mean all 176 are independent validation patients.

For model comparisons, keep target visits identical, weight patients equally and bootstrap patients rather than rows. Report paired MAE differences, interval score, width, visit and patient coverage; for the exploratory decline task report prevalence, Brier score, log loss, calibration and sensitivity/precision with uncertainty. Label subgroup results as descriptive when counts are small. External evaluation must freeze the full pipeline before receiving outcomes and verify patient/pretraining overlap, timing, diagnosis, imaging/PFT quality, treatment exposure and follow-up. Hold out complete sites or a later enrollment period where metadata permit; OSIC's public table does not establish site-held-out validation. Follow [TRIPOD+AI reporting guidance](https://www.bmj.com/content/385/bmj-2023-078378).

Death and transplantation must be captured explicitly in an external cohort. FVC after death is undefined, not an ordinary missing value. Examine informative visit frequency and dropout; prespecify joint longitudinal/event models or appropriate estimand and missing-data sensitivity analyses when these records exist. OSIC alone cannot validate those assumptions or recover unrecorded events.

### Useful features and the evidence each needs

1. A timeline showing measured PFTs, which observations the model actually used, forecasts and calibrated bands; future observations stay hidden until their time.
2. A decline-risk display with the reference measurement, actual forecast horizon, threshold definition and calibration status, plus an “insufficient follow-up/evidence” state.
3. A quality-aware path: explain why CT was rejected, keep clinical/history inference available, and disclose the age of the prior CT and latest PFT. Do not invent anatomical disease labels from attention maps.
4. A research visit-planning view showing expected reduction in forecast uncertainty after a hypothetical new PFT. This is a model-based information calculation, not a validated optimal appointment or a recommendation to delay care. Scheduling claims require a prespecified policy, realistic observation opportunities, clinician-defined costs, and prospective testing; retrospective visit records cannot establish outcomes at unperformed visits.
5. A reproducible case report that separates recorded findings, predictions and their limits, links provenance, and compares the available clinical and optional imaging forecasts. Any language-model layer summarizes verified fields and never invents diagnoses, treatment effects or explanations for the image model.

### Separate COPD protocol

For COPD, the verified full official report is GOLD 2026; also consult the 2026 GOLD/GLI joint spirometry statement. An accessible full official GOLD 2027 report was not verified in this review, so conference news is not substituted for the source document. Diagnosis requires appropriate clinical context and confirmed airflow obstruction; GOLD uses post-bronchodilator FEV1/FVC below 0.70. CT emphysema, airway changes or gas trapping can complement assessment and identify structural disease, but do not by themselves establish spirometric COPD. Pre-COPD and preserved-ratio impaired spirometry are distinct categories, and not every such patient develops obstruction. [GOLD 2026](https://goldcopd.org/2026-gold-report-and-pocket-guide/); [GOLD/GLI 2026 statement](https://pubmed.ncbi.nlm.nih.gov/41748283/).

Lock separate tasks after the acquired data dictionary is audited: prevalent post-bronchodilator obstruction for case finding; incident confirmed obstruction among baseline nonobstructed participants; continuous post-bronchodilator FEV1 change; and recorded moderate/severe exacerbations with explicit definition, exposure time and death handling. Include symptoms, exposure history, baseline ratio/FEV1 and prior exacerbations as strong clinical comparators. CT comparisons should include emphysema burden, airway-wall measures and, only when matched inspiratory/expiratory scans permit, air-trapping/functional small-airway measures. Do not estimate expiratory air trapping from an inspiratory scan alone. Prespecify age/reference-equation sensitivity analyses and repeat/borderline spirometry handling.

Recent COPDGene evidence already examines combined symptoms, imaging and physiology for five-year incident obstruction; the proposed novelty cannot be merely that CT plus spirometry predicts COPD. The useful question is reproducible incremental and calibrated information for a defined monitoring decision, compared with strong physiological controls, with independent validation. [2026 COPDGene primary study](https://academic.oup.com/annalsats/article/23/3/468/8435324). Keep development/validation patients and disease endpoints separate from OSIC. Public NLST self-report or incidental CT abnormalities are weak labels and cannot validate these spirometric or exacerbation endpoints.

The implemented initial COPD-related dataset is CDC NHANES 2007–2012, with 657 eligible adults: 253 from 2007–2008 for training, 233 from 2009–2010 for validation, and 171 from 2011–2012 reserved for temporal testing. Eligibility is fixed at ages 40–79, recorded bronchodilator selection, complete pre/post examinations, positive plausible FEV1/FVC volumes, and A/B quality grades for both volumes in each examination. The target is measured post-bronchodilator FEV1/FVC below 0.70. Allowed inputs are demographics, smoking, body measures and **pre-bronchodilator** spirometry; post values and quality information are kept outside predictors. See [CDC spirometry documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/SPX_F.htm) and the prepared cohort manifest.

NHANES selected bronchodilator testing using abnormal baseline physiology and safety screening. Missing post-testing outcomes are excluded, never labeled negative. The estimand is therefore obstruction among the selected/completed subgroup, with verification and completion bias; it is not population screening performance, clinical COPD adjudication, future decline, or CT-based COPD validation. Preserve MEC weights/strata/PSUs and show weighted sensitivity analyses without claiming they eliminate selection bias or yield population prevalence. Compare with the measured pre-bronchodilator ratio itself and a low-dimensional clinical logistic model. Keep the later-cycle test outcomes out of selection/calibration and report that this is a same-survey temporal evaluation. [CDC selection and weighting notes](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SPX_E.htm).

The implemented controls are the fixed pre-bronchodilator ratio rule, ratio-only regularized logistic regression, full clinical regularized logistic regression and conservative histogram gradient boosting. All preprocessing and coefficients/tree parameters use the 253 training patients; regularization/tree settings are selected by the 233 validation patients' unweighted Brier score, without a train-plus-validation refit. Report validation selection bias explicitly. At this stage the full clinical logistic control has validation AUROC 0.9161 and Brier score 0.1140, compared with 0.8980/0.1228 for ratio-only logistic and 0.9004/0.1240 for boosting. These are selected development results, not temporal-test evidence. The fixed rule has no assigned numerical probability, so its Brier/log-loss entries are undefined; its ranking metrics use negative pre-bronchodilator ratio, while its classification metrics use the fixed 0.70 threshold.

The baseline script's default mode never opens the temporal test records. A separate one-pass evaluation requires a joint-model freeze receipt with `status: locked_before_test` and the exact baseline selection SHA256, verifies the saved model hashes, and performs prediction without fitting or changing thresholds. Both unweighted and MEC-weighted descriptive metrics are saved. See baseline selection, validation metrics, and [evaluation script](../scripts/evaluate_copd_baselines.py).

### External data acquisition feasibility, checked 2026-11-14

No additional unrestricted downloadable cohort containing both linked raw fibrosis CT and adequate longitudinal FVC was verified in this review. These are documented access routes, not acquired datasets or promised approvals:

| Source | Verified access route and potential role | Unresolved requirements |
| --- | --- | --- |
| [OSIC Cloud](https://osicild.org/cloud/) | Multicenter anonymized HRCT/clinical repository; institutional membership and registration | Confirm linked repeated FVC, endpoint completeness and site metadata; deduplicate public OSIC and encoder pretraining; membership does not guarantee the needed cohort |
| [PFF Patient Registry](https://www.pulmonaryfibrosis.org/get-involved/pff-community-registry/current-research) | Clinical data and HRCT by ancillary-study proposal; non-CCN applicants can apply with a fee | Confirm usable dates, repeated PFTs, CT availability, external sites, permissions and event linkage for the specific request |
| [BioLINCC PANTHER-IPF](https://biolincc.nhlbi.nih.gov/studies/panther/) | Registered request for trial datasets; repeated FVC through 60 weeks can support a separately eligible clinical-model evaluation | Raw CT images are not explicitly advertised; verify rather than assume image release, treatment/case-mix comparability and available prediction inputs |
| [BioLINCC STEP-IPF](https://biolincc.nhlbi.nih.gov/studies/stepipf/) | Registered request for advanced-IPF trial datasets | Short follow-up and advanced physiology differ from the proposed endpoint; CT was collected, but downloadable raw images are not verified |
| [BioLINCC PF-ILD Proteomics](https://biolincc.nhlbi.nih.gov/studies/pf_ild_proteomics/) | Requestable non-IPF biomarker dataset with a documented decline/death/transplant progression endpoint | Verify actual longitudinal variables; not evidence that raw CT or all repeated PFTs are released; broadens disease scope only after auditing |
| [Boehringer Ingelheim via Vivli](https://vivli.org/ourmember/boehringer-ingelheim/) | Proposal/review, legal agreement and secure research environment for eligible study packages | Check current trial listing and whether raw HRCT is part of the package; a generic sharing policy is not confirmation of INPULSIS/INBUILD image access |
| [ASCEND Vivli record](https://search.vivli.org/doiLanding/studies/00005782/isLanding) | The current record explicitly states that this package is no longer available for requesting | Do not present ASCEND as an available acquisition route without a newly verified sponsor route |
| COPDGene / SPIROMICS | Separate controlled research-access candidates for COPD CT, physiology and longitudinal outcomes | Audit current application route, access scope, image release and independent-site eligibility before importing or training; no access submission is made by this protocol |

The primary-source review and source-specific limitations are recorded in clinical_monitoring_evidence.csv. An external cohort with clinical data alone can test the clinical forecasting path; it cannot establish the incremental validity of an imaging path.
