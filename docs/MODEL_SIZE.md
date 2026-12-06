# Current model size

Measured 2026-11-15T03:54:59.453164+00:00 from `checkpoints/lung_expanded_fit/best_training`. This is a size measurement, not a performance or clinical-validation claim.

The current cached-image-feature model has **1,723,541,318 neural parameters (1.724 billion)**. The fine-tuned addition is **2,966,342 parameters**, while the pretrained transformer stays frozen.

For a new raw CT scan, the frozen 3D NV-Reason encoder adds 147,049,024 parameters, making the complete executed pipeline **1,870,590,342 parameters (1.871 billion)**. The unused NV-Reason language/2D-vision components are not counted as executed lung-model parameters.

| Neural component | Unique parameters |
| --- | ---: |
| Executed Qwen transformer, including its input embeddings | 1,720,574,976 |
| Learned Qwen LoRA adapters | 1,605,632 |
| CT projector, missing-modality prefix, task heads and numeric-query modules | 1,360,710 |
| Cached-feature inference total | 1,723,541,318 |
| Additional frozen NV-Reason 3D image encoder | 147,049,024 |
| Full raw-CT executed pipeline | 1,870,590,342 |

There are also 24 fixed clinical-prior coefficient/intercept scalars in JSON. Numeric preprocessing and tokenizer constants are stored separately and are not included in the neural parameter count. The expanded-run receipt reports 2,966,342 trainable parameters, matching all LoRA and task/numeric checkpoint tensor elements.

## Actual disk use

The small adaptation checkpoint is not the whole deployable model: cached-feature inference still needs the pretrained Qwen folder. A new raw CT additionally needs a compatible image encoder. The table measures existing files, including local configuration, tokenizer and auxiliary files in each dependency folder.

| Existing files / dependency scope | Logical bytes | GB (10⁹ bytes) | GiB (2³⁰ bytes) | Allocated GB incl. directories |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned checkpoint only; requires pretrained base | 11,906,250 | 0.011906 | 0.011089 | 0.011932 |
| Qwen base folder | 4,079,448,540 | 4.079449 | 3.799283 | 4.079489 |
| Cached-CT inference: Qwen + adaptation | 4,091,354,790 | 4.091355 | 3.810371 | 4.091421 |
| Stored full NV-Reason dependency | 10,665,959,894 | 10.665960 | 9.933449 | 10.666131 |
| Raw-CT dependencies as currently stored | 14,757,314,684 | 14.757315 | 13.743820 | 14.757552 |

Only the selected adaptation checkpoint is counted; optimizer states, alternate experimental checkpoints, raw datasets, feature caches and virtual environments are not needed in these inference dependency totals.

## Why disk size exceeds the active weights

The official Qwen download stores an unused `lm_head.weight` tensor shard of 622,329,984 bytes, with 311,164,928 elements. The current `Qwen3Model`/`AutoModel` transformer does not execute that causal-language output head. Input token embeddings are counted once. No original file was removed or changed.

The full NV-Reason download stores its language model, 2D vision model and other unused weights. Actual feature extraction executes the `vision3d` module. Its saved tensor subset has 147,049,888 elements, including 864 buffer values, and a BF16 tensor payload of 294,099,776 bytes. A separate compact deployment now exports this subset exactly; see the compact package and parity reports below.

The complete local model library is larger: all pretrained model folders currently total 26.306 GB, and all experiment checkpoint folders total 1.042 GB. These are research-library snapshots, not the size of the selected lung model.

## Verified compact parent deployment

A separate compact package is available at `models/deployment/lung_compact_v1`. Its exact final bytes are in the deployment inventory. It contains only the selected frozen NV-Reason3D encoder plus the Qwen parent predictor; it does not include a full5B NV language model, GLINT or a later curve-head addon. The original weights remain retained, so this is a smaller deployment copy rather than freed storage.

Actual parity checks passed: BF16 Qwen hidden states, native CT tokens and regional features, and portable GPU head inference from `/tmp` all matched exactly. No quantization or output approximation was introduced. Package instructions.

## Measurement and reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/measure_model_footprint.py \
  --checkpoint checkpoints/lung_expanded_fit/best_training
```

Machine-readable inventory. Parameter counts use safetensors JSON headers; no full model or GPU allocation is performed. File sizes are measured from the filesystem. Allocated blocks use `stat.st_blocks * 512`, deduplicating hardlinks by device/inode and adding directory blocks. This does not measure storage-layer compression, reflink sharing or physical backend deduplication. File listings, header checksums, tensor dtypes and the exact counting rules are preserved in the JSON report. No data, weights or caches are deleted.
