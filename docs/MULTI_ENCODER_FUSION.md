# Shared Qwen decisions with multiple frozen CT encoders

**Archived v1 experiment.** The canonical fixed-layout rerun and raw-record runtime verification are in [MULTI_ENCODER_FUSION_V2.md](MULTI_ENCODER_FUSION_V2.md). V1 used variable Qwen encoding layouts; its scripts, checkpoints and results are preserved for provenance and are not the final canonical runtime benchmark.

The implemented model can combine both NV-Reason and GLINT image representations with the same frozen Qwen clinical decision model. Fifteen matched GPU fits compare five encoder choices across three paired seeds. **This experiment does not establish an improvement over the clinical ridge control.** The fitting error is low, while the existing validation error remains substantially higher; these heads should remain research candidates.

```mermaid
flowchart LR
    C[Baseline clinical assessment] --> Q[Frozen shared Qwen parent<br/>CT explicitly absent]
    C --> N[Nine baseline numeric inputs]
    Q --> S[Fixed parent annual FVC slope]
    Q --> T[Training-only Qwen PCA: 8]
    CT[Baseline CT] --> NV[Frozen NV-Reason 3D encoder]
    CT --> G[Frozen GLINT encoder]
    NV --> P1[Training-only PCA: 8]
    G --> P2[Training-only PCA: 8]
    O[Optional frozen DALE-2S / RadFinder] --> P3[Training-only PCA: 8 each]
    N --> F[Fixed 53-slot fusion input]
    T --> F
    P1 --> F
    P2 --> F
    P3 --> F
    M[Four image availability flags<br/>0.15 modality dropout during fitting] --> F
    F --> H[3,716-parameter learned curve adapter]
    H --> R[Four bounded quarter-year deviations]
    S --> A[Baseline-anchored FVC forecast]
    R --> A
    Q --> D[Unchanged parent COPD decision]
```

The shared Qwen route encodes each baseline assessment once with CT explicitly absent. Every arm therefore receives the same clinical language representation and annual-slope prior. The GLINT-only arm does not receive NV image-conditioned Qwen states. The 53 input slots contain nine standardized clinical values, eight Qwen PCA scores, eight scores for each of four CT banks, and four availability flags. Disabled banks receive zeros and a zero flag. Every arm uses the same `53 → 64 → 4` head and exactly the same initial weights for a given seed.

The adapter predicts bounded deviations of at most two liters at 0.25, 0.5, 0.75 and 1 year from the baseline pulmonary-function measurement. Linear interpolation is zero at baseline; after one year the last deviation stays constant while the frozen parent slope continues. It can forecast irregular requested times. It does not enforce a monotone disease trajectory or calibrated predictive intervals.

## Data and fitting controls

Only the original **65 fitting OSIC patients** and **29 validation OSIC patients** are read from the training and validation manifests, respectively. They contribute 451 and 206 future measurements. Patient IDs join immutable image arrays and audit receipts; they are not numerical or text model features. NIfTI metadata, free text, future FVC/Percent, outcome labels and target visit schedules do not enter the adapter inputs.

All clinical scaling, feature variance estimates, PCA loadings and PCA score scaling use the 65 fitting patients only. Each bank retains eight components, with deterministic randomized PCA seed 1729. The serialized artifact includes the original feature means, scales, variances and loadings. Validation outcomes are used for reporting and an explicitly exploratory best-validation checkpoint; they do not fit a scaler, PCA or gradient update.

The frozen image banks are NV-Reason regional 23,040 dimensions, GLINT 4,096, DALE-2S 5,120 and RadFinder 1,024. Each selected image array is checked against its source manifest SHA-256. All four arrays are available for every included patient, keeping the patient cohorts matched across arms. The model config pins each published encoder revision, the frozen Qwen parent checkpoint hashes and the validated type-preserving input protocol hash.

Every neural run uses 2,000 full-batch AdamW updates, learning rate 0.003 and weight decay 0.001. Independent per-patient/per-bank modality dropout has probability 0.15; dropping a bank zeros both its eight scores and its presence flag. Paired seeds 17, 29 and 43 draw the same four-bank dropout masks across arms. The primary comparison is the prespecified final update. Training-loss-selected and validation-MAE-selected checkpoints are also retained. The latter searches 100 evaluations on the same 29 patients and is exploratory.

The reference clinical ridge model uses the same nine baseline covariates, equal total weight per fitting patient and prespecified alpha 1. It is fitted afresh on the 65 patients without Qwen or CT inputs. It is a useful control when a more expressive model overfits.

## Measured results

Values below are equal-patient mean absolute FVC error in mL at the fixed 2,000-update endpoint. The uncertainty column is **sample standard deviation across three initialization seeds**, not a confidence interval or an estimate of external clinical uncertainty.

| Available image encoders | Fitting MAE, mean ± seed SD | Existing validation MAE, mean ± seed SD |
| --- | ---: | ---: |
| Clinical + shared Qwen, no images | 54.97 ± 1.00 | 245.37 ± 4.17 |
| Shared Qwen + NV-Reason | 56.98 ± 0.99 | 231.17 ± 11.53 |
| Shared Qwen + GLINT | 56.52 ± 0.43 | 221.70 ± 5.73 |
| Shared Qwen + NV-Reason + GLINT | 57.13 ± 0.84 | 242.11 ± 5.17 |
| Shared Qwen + all four image encoders | 57.37 ± 0.38 | 208.55 ± 7.86 |
| Clinical ridge control, deterministic | 147.60 | **167.49** |

!Fixed-step fitting and reused-validation error with seed variability

Exportable PDF, complete summary, CSV.

All four image encoders improve the fixed-step mean relative to the overfit clinical-Qwen adapter, but the ridge control remains better. Combining NV and GLINT does not outperform GLINT alone in this experiment. Exploratory best-validation checkpoint averages range from 188.88 to 196.32 mL across arms, which also fail to beat the ridge reference. The lower fitting errors demonstrate substantial memorization capacity; they do not demonstrate better patient generalization.

These 29 validation patients have been reused in earlier development. They are not a new independent benchmark. No original test, calibration or external outcome partitions are opened by these scripts. There is no claim of superiority, external clinical validation, risk calibration or clinical readiness, and this experiment does not promote a new default clinical model.

## Parameters and disk size

Each fusion head has **3,716 trainable parameters**, and all pretrained parameters stay frozen. This is an additional head on the frozen expanded Qwen parent; it does not use the separate 133,444-parameter flexible-trajectory head.

| Executed neural scope | Unique parameters |
| --- | ---: |
| Frozen expanded Qwen parent | 1,723,541,318 |
| Parent plus this fusion head, with cached CT representations | 1,723,545,034 |
| Additional NV-Reason 3D encoder | 147,049,024 |
| Additional GLINT image encoder | 304,680,960 |
| Raw-CT NV + GLINT fusion pipeline | **2,175,275,018** |

The selected example `checkpoints/multi_encoder_fusion_v1/nv_glint/seed_17/fixed_final` occupies **3,021,290 logical bytes**: 15,176 bytes of neural head weights, 2,996,444 bytes of frozen preprocessing/PCA arrays and 9,670 bytes of configuration/provenance. It still requires the shared Qwen parent and the chosen image encoders. All 45 research checkpoints occupy 135,957,618 bytes; that experiment library is not the size of one deployed model.

With the original full Qwen, NV and GLINT download folders, the retained dependency set for that example occupies **16,470,711,978 logical bytes (16.470712 GB / 15.339546 GiB)**. This includes unused components in the upstream full downloads and is larger than the executed image modules. Exact fusion dependency inventory.

The earlier 3.763 GB compact package contains the Qwen parent and the selected NV image encoder only. It does not contain GLINT or these fusion checkpoints. [Parent model and compact-package size details](MODEL_SIZE.md). Original weights and historical results remain retained.

## Deployment and reproduction

`MultiEncoderFusionPredictor.load(checkpoint, device)` reconstructs the saved transforms and neural head. `predict(records, bank_features, qwen_features, base_slopes, elapsed_years)` accepts baseline records, explicitly supplied image arrays, the pinned CT-absent Qwen feature rows and parent annual slopes in liters/year. It returns FVC forecasts, four nodal deviations, the bank availability mask and a per-patient clinical-only fallback flag.

An omitted bank or a whole-row NaN array marks that image unavailable. The model does not recover images by patient ID or by a path in the clinical record. A partially nonfinite image row is rejected. Missing-modality outputs are finite and bounded at the adapter level, supported by training dropout; that behavior is not a missing-modality accuracy guarantee. Runtime callers should check the saved encoder revision and array hash. The shared-parent command-line wrapper additionally validates baseline inputs and encoder provenance.

The parent COPD decision head is unchanged. COMET and TCGA clinical assessments are supported by the broader parent/curve system, but these fusion adapters were not trained or validated on those cohorts. This fibrosis experiment supplies no new COPD classification or early-COPD evidence.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python scripts/train_multi_encoder_fusion.py --gpus 0,1,2,3,4,5,6

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/report_multi_encoder_fusion.py

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_multi_encoder_fusion.py
```

The completed run performed **30,000 actual GPU updates** across seven NVIDIA B200 GPUs. Artifact audit rechecks 376 selected frozen arrays, all four source manifests, the seven parent files and every saved head/transformation. Cached-input runtime parity confirms the loaded NV+GLINT GPU predictor reproduces all 29 patients' saved forecasts within 0.000085 mL when supplied the saved Qwen features and slopes. This check covers the adapter and does not establish parity across raw-record Qwen encoding batch layouts. Each image branch affects predictions, and all-missing inputs produce finite forecasts with explicit fallback flags. Safety tests cover labels, IDs, paths and prompt poisoning, disabled-bank isolation, temporal anchoring, missing inputs, frozen transformations and save/load parity.
