# Frozen nnFoundation native CT encoder

The larger medical encoder is downloaded and has produced verified features for the current **65 fitting and 29 reused-validation OSIC patients**. The released nnFoundation checkpoint contains **674,308,849 tensor elements**, but its executed image encoder has **551,364,704 parameters**. The remainder consists of the MAE decoder, reconstruction upsampler and mask token. The encoder is approximately 1.81 times  GLINT's 304,680,960visual parameters; calling all 674M elements the deployed visual encoder would overstate its size.

The source is [MIC-DKFZ/nnFoundationViT](https://huggingface.co/MIC-DKFZ/nnFoundationViT/tree/c691f2115140458ec64017712eb8ebbc8dde6ae4), revision `c691f2115140458ec64017712eb8ebbc8dde6ae4`. Its 2,697,595,195-byte checkpoint matches publisher LFS SHA256 `022ad18fc38885f6591f1e10c44e98d154019db92ca90f78f796f882013600ac`. The model card and weights use CC-BY-SA-4.0. The author architecture/training source is pinned at [nnssl commit 3d774e9](https://github.com/MIC-DKFZ/nnssl/tree/3d774e942256bd70e5e264c6b94fa38e25f7ed74). Pretraining used 2.16M CT/MR/PET volumes; CT-RATE is a downstream dataset in the checked paper rather than a verified pretraining source. Neither stronger longitudinal FVC forecasting nor absence of OSIC pretraining overlap follows from the public descriptions.

## Executed architecture and environment

The image path is the original patch stem plus 40-layer Primus/EVA encoder, width 1056,16 attention heads and 8³ voxel tokens. All 925 selected image tensors loaded strictly and matched their original FP32 values. All 40 blocks use the publisher's SDPA path. No decoder, text model, report, clinical label or patient identifier enters image inference. Its 1,824,768-element rotary-position buffer is nonpersistent and is included in frozen-state checks rather than the parameter count.

The source adaptation plan records training-only patch dropout 0.8 and stochastic depth 0.2. Both are identity during evaluation. The frozen constructor disables these training-only modules; it does not remove learned image weights or drop image tokens. This also avoids an obsolete training-only `PatchDropout(return_indices=...)` signature in the publisher dependency. All 13,824 spatial tokens remain present per192³tile.

The reviewed runtime uses separately unpacked `dynamic-network-architectures==0.4.4` and `timm==1.0.22` source under `metadata/models_sources/nnfoundation_vit/runtime`. The main environment was not modified. Run the extractor as its standalone process so that another application's pre-imported timm version cannot replace this pinned runtime. Source-package wheel hashes and copied licenses are retained; the source wheel archives were removed after unpacking.

## Native CT coverage

The released input contract specifies z-score normalization, no spacing resampling and a recommended 192³ patch. A single central patch would miss large parts of a 512² native chest CT. This implementation therefore:

1. Rebuilds physical HU volumes from the selected source DICOM slices, rechecking every source byte hash and the physical affine. Original DICOM files remain unchanged.
2. Permutes/flips native voxel axes to LPS orientation without interpolation, then uses Z/Y/X array order. It records the resulting affine in RAS world coordinates and the native voxel spacing.
3. Normalizes the full native image to zero mean/unit variance. Short axes receive zero padding after normalization. There is no HU clipping, spacing resampling or image resizing.
4. Covers every original voxel with 192³ tiles at evenly distributed native starts. The current 94 patients required **1,665 tiles**. Every forward uses batch 2; a short final tile batch duplicates its last tile and assigns the duplicate zero pooling weight.
5. Pools 1056-dimensional global features and eight fixed source octants. Inverse-overlap voxel weights prevent overlapping tiles from over-counting native tissue. Global pooling-weight totals are checked against the source voxel count. These regions are geometric octants, not segmented lungs, lobes or lesion measurements.

The bank is `results/encoder_benchmark/features/nnfoundation_vit/manifest.json`. Each patient has a 9,504-dimensional array (global then eight octants) and a separate 1,056-dimensional global array. Per-case receipts preserve HU-input hashes, orientation, spacing, normalization statistics, padding, exact tile starts, effective pool weights and array SHA256 hashes. All feature values are finite; no feature column is constant across the 94 patients.

## Actual verification

- Downloaded checkpoint size and SHA256 match the publisher record. `torch.load(weights_only=True)` loads the published format without unrestricted pickle loading.
- Corrected CT-RATE physical-HU inference passed with a finite 9×1056 feature result. This was a technical smoke input, not additional outcome training data.
- Seven B200 workers completed the 94-patient extraction in 173.36 seconds including loading and audits. All seven workers had identical frozen parameter/buffer digests before and after inference; no parameter required gradients and no gradients appeared.
- Merging rechecked all 188 regional/global arrays, patient coverage and frozen-state receipts. A fresh extraction of one patient's complete native volume on a different B200 matched the saved feature array **bit-exactly**.
- Fifteen CPU tests verify complete axis coverage, post-normalization padding, finite-input rejection, spatial pooling and inverse-overlap voxel conservation. Scoped Ruff checks pass.

Evidence: CT smoke, seven-worker execution, different-GPU replay, native input provenance, source integrity.

## Reproduce

The native NIfTI files are a disposable 11.11 GB cache. Their per-file hashes and source-DICOM identities remain in the native manifest. Rebuild only these 94 cases and verify that the HU/geometry hashes reproduce before extracting again:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/prepare_nnfoundation_native.py
```

Extract a shard in a fresh output namespace; use shard indices 0 through 6 with `--num-shards 7`, one per available GPU. Preserve an existing bank or explicitly resume completed feature arrays.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/encoder_nnfoundation.py \
  --device cuda:1 --batch-size 2 --num-shards 7 --shard-index 0 \
  --output-dir results/encoder_benchmark/features/nnfoundation_replay
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/merge_nnfoundation_features.py \
  --output-dir results/encoder_benchmark/features/nnfoundation_replay
```

This addition supplies a larger frozen representation for the next training-only model-selection experiment. Its extraction tests do not establish FVC/COPD accuracy, external generalization, calibration or clinical readiness.
