# COPD spirometry waveform model

The fitted ensemble estimates the probability that measured post-bronchodilator FEV1/FVC is below 0.70, using information available before bronchodilation. It was developed for NHANES participants aged 40–79 who completed the bronchodilator protocol and met the project's A/B spirometry quality criteria. A separate clinical-only prediction is available when the baseline waveforms are missing.

## Performance on later survey cycles

All models in each column were evaluated on the same people. Lower Brier scores indicate better probability estimates. A higher AUROC indicates better ranking.

| Model | 2009–10 Brier | 2009–10 AUROC | 2011–12 Brier | 2011–12 AUROC |
|---|---:|---:|---:|---:|
| Curve ensemble | **0.1103** | **0.9226** | **0.1308** | **0.8938** |
| Same study, clinical-only ensemble | 0.1129 | 0.9167 | 0.1353 | 0.8911 |
| Earlier locked shared head | 0.1140 | 0.9161 | 0.1404 | 0.8876 |
| Earlier clinical logistic regression | 0.1140 | 0.9161 | 0.1404 | 0.8876 |
| Earlier clinical gradient boosting | 0.1240 | 0.9004 | 0.1332 | 0.8923 |
| Expanded Qwen head used by the research CLI | 0.2056 | 0.8490 | — | — |

The 2009–10 validation cycle includes 233 people. The 2011–12 temporal test includes 171. Every eligible person in both cycles had an acceptable baseline waveform. On the temporal test, the curve model had 82.0% sensitivity and 80.5% specificity at the fixed 0.5 threshold. The earlier locked shared head had 80.9% sensitivity and 78.0% specificity.

The temporal-test change in Brier versus the locked shared head was −0.0096, with a paired patient-bootstrap 95% interval of −0.0205 to +0.0004. Adding curves to the new clinical ensemble changed Brier by −0.0045, with an interval of −0.0099 to +0.0007. Both intervals include zero. Both later cycles have appeared in earlier project evaluations. Independent performance, population screening performance and applicability to CT-only patients remain open. Validation metrics · Temporal-test metrics

## What was fitted

The three public CDC releases contain 108,939 maneuvers. Applying the baseline and acceptability filters yielded 94,434 maneuvers for processing. The feature banks contain 20,246 participants across the releases. The supervised experiment used the existing 657-person eligible cohort. The training cycle contributed 253 people. Each patient had one vote in the objective regardless of how many maneuvers they performed. [CDC documentation](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/SPXRAW_F.htm) · Asset hashes and single-patient replay

The waveform reader selects acceptable pre-bronchodilator expirations, applies each maneuver's BTPS correction factor and summarizes curve shape over time and expired volume. It takes the median across each person's acceptable maneuvers and measures between-maneuver variation in the one-second volume fraction. These research features supplement the published clinical spirometry inputs.

Two frozen TabICLv2 models use the historical patients as labeled context. One predicts obstruction directly. The other estimates quantiles of the post-minus-pre change in FEV1/FVC and uses those quantiles to calculate the probability of crossing 0.70. Clinical logistic regression and Bayesian ridge models provide simpler alternatives. Five patient-level folds within 2007–08 supplied out-of-fold predictions for choosing nonnegative blend weights by regularized Brier score. Both the weights and full training context were saved before evaluating the later cycles. The fit used four B200 GPUs with a 104-CPU allocation. [Pretrained weights](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19) · Fitted checkpoint

## Run a prediction

From the project root, run the target-free demonstration on a single GPU.

```bash
.venv/bin/python scripts/predict_copd_curves.py \
  --record-json results/copd_curves_v1/demo_input.json \
  --cdc-bank validation --device cuda:0
```

For a new patient, supply their clinical JSON in the demo format. Omit `--cdc-bank` for the clinical-only model, or pass `--curve-json FILE` for waveform inference. The curve file contains the same `patient_id` and a `maneuvers` array. Each maneuver must provide `SPATTYPE` (Pre), `SPAACC` (Y/N), `SPXRAW` (comma-delimited changes in mL per 0.01 seconds at ATPS), `SPXPTS` (sample count) and `SPAFACT` (BTPS factor). The result identifies the prediction route and checkpoint. CPU inference is available with `--device cpu`. Example input · Example prediction

## Reproduce in a separate project copy

With the project environment and historical clinical records in place, the commands below download the pinned assets, build feature banks, fit the model, and evaluate it. They write to the versioned paths shown above. The fit uses the available CPU allocation and up to four visible GPUs, one per foundation-model component.

```bash
.venv/bin/pip install -r requirements-copd-curves.txt
.venv/bin/python scripts/download_copd_curve_models.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/prepare_copd_curves.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/train_copd_curves.py fit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/train_copd_curves.py evaluate
```
