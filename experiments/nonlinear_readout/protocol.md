# Fixed exploratory protocol: bounded nonlinear acquisition readouts

Fixed 2026-12-03 before fitting or scoring this candidate. This is a bounded attempt to improve the strong acquisition-specific ridge readout using only existing features. The already studied evaluation cohort is reused; results are exploratory internal evidence, not independent validation.

## Data and comparisons

Use the unchanged v12 opposite-manufacturer encoders, fixed ten-patient support draws and common evaluation sets from `results/fewshot/draws.json`. There are eight fitting tasks: GE/Siemens × chest/abdomen × draws0/1. Patients, all their slabs and all acquisition conditions stay together in validation folds. Sort support IDs and assign round-robin to five folds. There are separate readouts for view strides1,2,4,8. Stride1 training pools the same five simulated dose levels as the published adapter; other strides use the matching acquisition. All conditions and slabs within each patient receive equal weight; patients receive equal total weight.

The primary comparator is the published acquisition-specific ridge adapter (mean sparse R² about0.813), not the weaker earlier full-view-only fine-tuning recipe. Recompute its support-validation path using the exact published normalization and penalties0.1,1,10,100,intercept-only, and require agreement with stored validation losses and support IDs. Identity is an additional simple candidate. Full-view supplied-dose evaluation additionally compares the strongest existing final-convolutional-block refinement. That refinement uses ten support patients from each of two regions; the new head uses ten from one region. These are comparisons of complete adaptation recipes.

## New candidate and selection

Candidate correction: `x + bias + scale * 3*tanh(MLP(clamp((x-center)/scale,-20,20))/3)`. MLP has one SiLU hidden layer of width16 or64 and a512-dimensional output, initialized to zero. Center, mean residual bias and per-channel target standard deviation (floor1% of its median) are fitted using inner-training patients only, exactly as the ridge path. No evaluation feature, evaluation score or held-out support patient enters normalization or optimization.

Fit using patient-equal full-batch float32 AdamW, learning rate0.005 following a cosine schedule defined over400 updates, weight decay0.001, gradient norm clip1, and loss equal standardized squared error plus0.01 times mean squared normalized correction. Record checkpoints100 and400. All runs use deterministic task/fold/width-derived seeds; there is no repeat-seed search. For final100-step refits retain the400-step learning-rate schedule.

Select using mean per-patient standardized squared validation error across all ten support patients. Search identity, intercept, four ridge penalties, and the four neural width/checkpoint options. Deviate from the published support-selected ridge/intercept model only if the best candidate reduces validation error by more than1% relative. Refit the chosen recipe on all ten support patients. Also refit the support-selected best neural recipe for a prespecified secondary comparison, even if the primary selector retains ridge. Save support-only per-patient validation losses, selected recipes, normalization, model state and source hashes. Evaluation is performed once only after all eight tasks complete; no tuning follows these scores.

## Endpoints and decision rule

Primary endpoint: equal-weight mean across four manufacturer/region groups of per-feature R² change at stride8 for the support-selected recipe versus the published adapter, averaging the two fitted draws. Use2000 whole-patient bootstrap resamples within group, paired across every model/draw/condition. Report all four groups, each draw, identity, matched intercept, published adapter, selected recipe, and support-selected neural recipe. Report routine and supplied reduced dose plus every simulated dose/stride condition; no multiplicity correction.

A candidate is only eligible for a separately reviewed future release if all prespecified criteria hold: (a) stride8 equal-group paired95% interval lower bound is greater than0 versus the published adapter; (b) each group's stride8 lower bound is greater than−0.01; (c) supplied full-view equal-group lower bound is greater than−0.005 versus the stronger final-block-refined baseline; and (d) all provenance, completeness and serialization checks pass. These thresholds do not constitute independent clinical validation. A failed gate is reported as a failed improvement attempt, with prior models retained. RC1/RC2 are never changed by this experiment.

## Execution bounds

One pass over eight fitting tasks on up to eight free GPUs; each fits four acquisition modes, five support-validation folds, two neural widths, and at most two final refits per mode.400 updates is a hard limit. Completed task outputs are reused only when protocol/code/source hashes agree. An interrupted individual fit is restarted from its fixed seed; there is no expansion of candidate space or new cohort acquisition. The queue may start only after the current twelve-seed series and its finalizer have completed. CPU-only synthetic smoke and independent tests must pass before READY.json is written.
