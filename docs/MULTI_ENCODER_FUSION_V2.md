# Fixed-layout shared-Qwen CT fusion

This is the canonical fusion rerun. It combines frozen NV-Reason and GLINT image representations with shared, frozen Qwen clinical decisions, using **15 new GPU fits and 30,000 actual updates**. The model supports both image encoders, but this experiment still does not beat the clinical ridge control and does not promote a new default clinical model.

The [archived v1 study](MULTI_ENCODER_FUSION.md) and all its original checkpoints, scripts and results remain retained. A numerical replay audit found that variable BF16 Qwen encoding layouts changed some cached annual slopes by up to 24.05 mL/year. The v2 fusion study therefore re-encodes all 94 baseline assessments using `validated_numeric_types_fixed_b8_t256_v3`: every parent forward uses exactly eight rows and 256 right-padded text positions. The final short batch duplicates its last record and discards duplicate outputs. A single assessment follows this same layout.

## Model and data

```mermaid
flowchart LR
    B[Baseline clinical assessment] --> Q[Frozen shared Qwen<br/>CT absent, fixed B8 / T256]
    Q --> P[Fixed annual FVC slope]
    Q --> T[Eight training-only clinical-Qwen PCA scores]
    B --> N[Nine baseline numeric inputs]
    CT[Baseline CT] --> NV[Frozen NV-Reason 3D]
    CT --> GL[Frozen GLINT]
    NV --> PN[Eight training-only NV PCA scores]
    GL --> PG[Eight training-only GLINT PCA scores]
    O[Optional frozen DALE-2S and RadFinder] --> PO[Eight PCA scores each]
    T --> F[Fixed 53-slot input]
    N --> F
    PN --> F
    PG --> F
    PO --> F
    M[Four availability flags<br/>0.15 modality dropout] --> F
    F --> H[3,716-parameter curve adapter]
    H --> D[Four bounded quarter-year deviations]
    D --> A[Baseline-anchored FVC forecast]
    P --> A
    Q --> C[Unchanged parent COPD decision]
```

Every arm receives the same frozen CT-absent Qwen representation and slope. This prevents the GLINT-only arm from receiving NV image-conditioned latent features. Each head has identical `53 → 64 → 4` architecture and paired seed initialization. Inputs contain nine baseline clinical variables, eight common Qwen PCA scores, four banks of eight image PCA scores, and four bank-presence flags. Inactive banks use zero image scores and zero presence flags.

The model predicts four deviations bounded to ±2 liters at 0.25, 0.5, 0.75 and 1 year from the actual baseline pulmonary-function measurement. Interpolation is zero at baseline. After one year the last deviation remains constant while the frozen parent slope continues. Irregular requested times are supported. The curve is not constrained to decline monotonically and is not a calibrated predictive interval.

The matched cohort is the same **65 original fitting OSIC patients and 29 repeatedly used original validation OSIC patients**, with 451 and 206 future observations. No test, calibration or external outcome partitions are opened. This numerical correction does not create a new independent validation cohort. IDs join image arrays and receipts; they are not model features. Free text, future values, labels, NIfTI metadata and target visit schedules do not enter the head inputs.

Clinical scaling, input variance, PCA loadings and PCA-score scaling use only the 65 fitting patients. Eight components per bank use deterministic randomized PCA seed 1729. The frozen banks contain NV regional 23,040-dimensional, GLINT 4,096-dimensional, DALE-2S 5,120-dimensional and RadFinder 1,024-dimensional image-only arrays. All four banks cover every included patient and all selected arrays pass their pinned manifest SHA checks.

Each fit uses 2,000 full-batch AdamW updates, learning rate 0.003, weight decay 0.001 and seeds 17, 29 and 43. Independent per-patient/per-bank dropout of probability 0.15 zeros image scores and the corresponding flag. Every arm draws the same four-bank masks for its seed. The primary endpoint is the fixed final update. Training-loss-selected checkpoints are retained; best-validation checkpoints search 100 evaluations on the same 29 patients and remain exploratory.

## Canonical measured results

Values are equal-patient future FVC MAE in mL. The ± quantity is the sample standard deviation across three paired seeds, not a confidence interval or external clinical uncertainty.

| Image encoders | Fitting MAE, mean ± seed SD | Existing validation MAE, mean ± seed SD |
| --- | ---: | ---: |
| Clinical + shared Qwen, no images | 54.49 ± 0.14 | 238.79 ± 7.29 |
| Shared Qwen + NV-Reason | 56.76 ± 0.70 | 231.06 ± 9.71 |
| Shared Qwen + GLINT | 56.33 ± 0.33 | 230.53 ± 5.20 |
| Shared Qwen + NV-Reason + GLINT | 57.29 ± 0.21 | 241.87 ± 6.55 |
| Shared Qwen + all four encoders | 57.39 ± 0.57 | 209.97 ± 6.68 |
| Clinical ridge control, deterministic | 147.60 | **167.49** |

!Fixed-layout fitting and reused-validation comparison

Scientific PDF, complete metrics and descriptive paired comparisons, CSV.

The fixed-step all-four arm is better than the overfit clinical-Qwen head, but the prespecified alpha-1 clinical ridge control remains better than every neural arm. NV+GLINT does not outperform either individual encoder here. Exploratory best-validation averages range from 189.30 to 195.11 mL and also fail to beat the ridge reference. The low fitting errors show memorization capacity, not better patient generalization. No superiority, clinical readiness, early-COPD detection, risk calibration or treatment claim follows from these data.

## Raw-record deployment verification

Actual GPU verification independently reconstructs all **94 raw baseline assessments**, forces CT absent for Qwen, runs the frozen parent and then runs the loaded NV+GLINT adapter. All 2,080 Qwen feature values and parent slopes match the canonical caches **bit-exactly** for all patients. Single-intake and multi-intake Qwen outputs also match bit-exactly. Forecasts match saved training outputs within 0.000230 mL for fitting patients and 0.000135 mL for validation patients; this small difference comes from forecast arithmetic precision.

Removing either NV or GLINT changes actual GPU predictions. Omitted images produce finite adapter outputs and explicit availability/fallback flags, supported by training modality dropout; this is not an accuracy guarantee for missing modalities. Runtime image arrays are explicitly supplied, with a pinned encoder revision and hash. The predictor never discovers an image by patient ID. Whole-row NaN marks an unavailable bank; partially nonfinite available rows are rejected.

The model config pins the parent checkpoint file hashes, v3 layout source hash, reused v2 baseline-intake hash, encoder revisions, PCA artifact and fixed B8/T256 policy. `MultiEncoderFusionPredictor.load` and its `coefficients`/`predict` methods serve the saved head. The raw-record command-line wrapper uses the pinned v3 encoder before calling the adapter. The parent COPD head stays unchanged. These fusion heads were fitted only on OSIC fibrosis; they add no COMET, TCGA or COPD validation evidence.

## Parameters and disk

| Neural scope | Unique parameters |
| --- | ---: |
| Frozen shared expanded Qwen parent | 1,723,541,318 |
| Additional trainable fusion head | 3,716 |
| Cached-image parent + head | 1,723,545,034 |
| Additional frozen NV image encoder | 147,049,024 |
| Additional frozen GLINT image encoder | 304,680,960 |
| Raw-CT NV + GLINT pipeline | **2,175,275,018** |

The example `checkpoints/multi_encoder_fusion_v2/nv_glint/seed_17/fixed_final` occupies **3,022,171 logical bytes**: 15,176 bytes of neural head weights, 2,996,478 bytes of preprocessing/PCA arrays and 10,517 bytes of configuration. It requires the frozen parent and selected image encoders. The retained original dependency folders total **16,470,712,859 bytes (16.470713 GB / 15.339547 GiB)**, including unused upstream components. Exact inventory.

The separate verified 3.763 GB compact package contains the parent and NV image encoder only, without GLINT or fusion heads. [Parent footprint](MODEL_SIZE.md). All original models and prior experiment artifacts remain retained.

## Reproduce and audit

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python scripts/train_multi_encoder_fusion_v2.py --gpus 0,1,2,3,4,5,6

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  scripts/verify_multi_encoder_fusion_v2.py --device cuda:0

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/report_multi_encoder_fusion_v2.py

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_multi_encoder_fusion.py tests/test_multi_encoder_fusion_v2.py
```

Final artifact audit passes for 376 frozen arrays, four bank manifests, seven parent checkpoint files, all 45 heads and their training-only transformations, matched initialization, both input-source hashes and the full raw-record runtime path. All 21 targeted tests pass, including outcome/identifier/prompt/path isolation, disabled-bank isolation, missing-modality behavior, temporal anchoring, frozen transformations, save/load parity, rejection of the old numerical protocol and preservation of the archived v1 trainer hash.
