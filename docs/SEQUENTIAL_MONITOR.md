# Measurement-updated FVC research forecasts

The new monitoring path keeps the original baseline CT/clinical forecast and updates it when explicitly observed follow-up FVC measurements become available. It does not require a repeat CT. The original baseline clock stays fixed; a separate current assessment clock controls which measurements can enter a prediction.

On **29 reused OSIC validation patients and 148 identical future measurements**, the two-update convex blend reaches **152.26 mL MAE**, versus **174.44 mL** for the static foundation prior, **157.71 mL** for most-recent-FVC persistence, and **158.19 mL** for Gaussian updating. The paired improvement intervals include zero. After only one update, the blend's **193.39 mL** is worse than the static prior. Improvement is neither monotonic nor clinically established.

These conditional results use later information and a matched target subset. They must not be compared directly with the baseline-only clinical reference's 167.49 mL on all 206 validation targets.

## Fitting and replay

The Gaussian model represents shared error in measured baseline FVC, patient slope variation, integrated slope diffusion and follow-up measurement noise. A prespecified 192-candidate covariance grid was fitted on the **65 training patients only**, using mean forecasts from previously saved honest outer-fold predictions. Each patient's prior was checked against its saved fold's training/held-out identities. The selected SDs are baseline 160 mL, slope 250 mL/year, diffusion 250 mL/year^1.5 and observation 120 mL. Fitting minimizes equal-patient mean per-visit Gaussian negative log likelihood.

The optional blend fits three nonnegative, unit-sum weights over the static prior, most recent FVC and Gaussian update. Separate one- and two-observation heads use 65 training patients and a fixed MAE-plus-small-shrinkage objective. Its nuisance Gaussian model also saw all 65 fitting outcomes, so the blend's fitting scores are **not unbiased OOF performance estimates**. Weights and source identities were locked before the new validation replay. See [the blend report](DYNAMIC_BLEND.md).

All update counts use the same patients and future targets starting at each patient's third follow-up visit. At update count one or two, only the first one or two earlier visits are supplied. Baseline-only, recent-value and recent-slope controls use the same target panels. No old test/calibration outcomes are used. These are time-ordered retrospective development replays, not independent prospective validation.

!Matched monitoring replay

Scientific PDF, Gaussian metrics, independent matched replay audit, independent blend comparison.

## Prediction interface

`scripts/predict_lung_monitor.py` loads a regularized or stacked linear prior, or serves the two-scale curve without measurement updating. Existing COPD and COMET routes remain available through `predict_lung_research.py`.

An observation file must bind measurements to the same patient:

```json
{"patient_id": "same-id-as-baseline-record", "observations": [{"week": 5, "fvc_ml": 2900}, {"week": 7, "fvc_ml": 2880}]}
```

The assessment week is mandatory when observations are supplied. Every observation must be unique, after the original assessment and no later than the current one; forecasts must follow it. Supplied target lists and text never become features. This audited demonstration uses a fitting patient's recorded inputs:

```bash
.venv/bin/python scripts/predict_lung_monitor.py \
  --record-json results/model_improvement_v1/demos/record.json \
  --feature-manifest results/robust_model_extension_v1/demos/image_features.json \
  --observations-json results/model_improvement_v1/demos/observations.json \
  --assessment-week 7 --weeks 26 52 --update-mode blend \
  --output /tmp/updated_lung_forecast.json --device cuda:0
```

Gaussian updating is the default; `--update-mode blend` selects the separately fitted mixture for exactly one or two observations. Gaussian output includes **pointwise, model-based** observation bands. They are not clinically calibrated or simultaneous trajectory guarantees. The blend does not inherit those bands.

Output reports changes from original baseline, active/fallback feature banks, training-support checks and each PFT's innovation against information strictly preceding it. A three-SD discrepancy flag is descriptive, not a diagnosis, measurement-error adjudication or calibrated risk. Forecasts beyond the original 52-week study window are flagged for abstention from interpretation.

Cached baseline representations avoid repeating encoder work at follow-up. A cached `qwen_base_clinical` feature entry must additionally carry `baseline_prompt_sha256`, binding it to the allowlisted original baseline prompt. New PFTs belong in the separate observation file; they must not silently replace that baseline snapshot. The cached demonstration manifest serves identical forecasts on CPU; fresh original-Qwen GPU encoding was checked against it exactly.

The loaded-monitor replay audit checks saved predictions, future-field invariance, checkpoint locks and matched targets. A failed startup caused by an OOF fold-list indexing assumption was preserved separately and corrected before fitting or validation.
