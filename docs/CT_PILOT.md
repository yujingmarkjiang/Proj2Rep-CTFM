# Actual CT-FM adaptation pilot

Completed: 2026-11-14. **Research engineering only. No early-diagnosis, treatment-benefit or clinical-readiness claim is supported by this pilot.**

## What ran

- Strictly loaded the downloaded CT-FM SegResEncoder checkpoint and adapted its final encoder stage on GPUs 0–3 using four-process distributed training.
- Completed 160 optimizer updates; 56,631,296 parameters were trainable. This is encoder weight fine-tuning, not a trained diagnostic head or a projector-only experiment.
- Used paired cosine alignment, a frozen original-feature anchor, and a differentiable global-batch variance guard. Global batch: eight distinct training participants per update, with two reconstruction views each. Learning rate: 0.00002; seed: 20261114.
- First four encoder stages stayed in evaluation mode with frozen weights. The last stage contained BatchNorm3d, which updated rank-local running statistics during training. Saved checkpoints contain rank-0 running statistics; this affects interpretation below.

The base checkpoint SHA-256 is `b521ff13764ad0fce67f8ad2e5aa9ccc0823f69e4544b446581d8a2dee686215`. The run configuration, trainable tensor names and hashes are in `configs/ct_pilot_run.json`.

## Data and geometry

The complete RIDER download contains 32 participants, but this pilot obtained 61 suitable reconstruction pairs from **31 independent participants**. Fixed patient partition: 19 train, six validation and six test. All acquisitions/reconstructions of a participant remain together. The source and split manifest is `results/ct_pilot/manifest.json`.

Pairs required matching patient, study, AcquisitionDate, AcquisitionTime and FrameOfReferenceUID, with different reconstruction kernels. This is a metadata-defined same-acquisition reconstruction comparison; it is not an independent biological test–retest study or a progression study. Missing acquisition metadata, localizers/small series, changing geometry and duplicate/irregular slice positions were excluded. The raw DICOM data were not changed.

Each pair was resampled to the same common physical thoracic grid, in SPL axis order, at 64×64×64 voxels. Per-slice HU slope/intercept were applied; values were clipped to HU[-1024,2048] and scaled to[0,1]. This is coarse whole-thorax engineering preprocessing and can remove small/early lesion detail. It is not a clinically validated whole-lung preprocessing pipeline. The 61 compressed pair caches occupy 45,732,983 bytes; hashes were checked after training.

CT-FM was pretrained on broad IDC data, so these adaptation-held-out participants may already have appeared in foundation pretraining. They are not claimed to be pretraining-unseen external patients. No private treatment data were used.

## Checkpoint selection and negative finding

Validation was evaluated every 40 updates. An adapted checkpoint was eligible only if its validation between-patient feature variance and mean between-patient cosine distance each retained at least 80% of the corresponding original-model value. Among eligible checkpoints, lower reconstruction-pair cosine drift was preferred. These are engineering guards, not clinical acceptance thresholds.

**Step 40 was selected.** Steps 80, 120 and 160 failed the between-patient cosine-distance retention guard, despite lower within-pair drift. Thus the final checkpoint must not be presented as the preferred result. `checkpoints/ct_pilot/final.pt` is retained for audit; it was rejected by the validation selection rule.

The baseline embeddings were computed before adaptation; the adapted test result was evaluated only after selecting step 40 using validation. No test-driven hyperparameter changes or reselection were made. The later BatchNorm ablation is explicitly post hoc and is not a new independent test.

## Primary technical holdout results

Six held-out participants, 12 reconstruction pairs, with metrics aggregated over participants:

| Measurement | Original CT-FM | Selected adapted checkpoint |
| --- | ---: | ---: |
| Within-pair cosine distance; lower is more stable | 0.030101 | 0.023683 |
| Between-patient cosine distance | 0.045886 | 0.044336 |
| Between-patient raw feature variance | 7.661949 | 11.815356 |
| Effective rank; finite-sample maximum five | 3.663 | 3.711 |
| Cross-reconstruction patient retrieval recall@1 | 0.667 | 0.667 |
| Mean reciprocal retrieval rank | 0.733 | 0.806 |

The selected full adaptation reduced reconstruction-pair cosine drift by about 21.3% in this small technical holdout. The paired mean change was -0.006418; a participant-bootstrap interval was [-0.012431, -0.000579]. With six participants this is exploratory, not evidence of general clinical improvement. Recall@1 did not improve. Raw variance and effective rank did not suggest a constant-vector collapse, but this does not prove that pathology information was preserved.

Actual metric JSONs include participant-level values, uncertainty and validation results: `results/ct_pilot/baseline_metrics.json`, `results/ct_pilot/evaluation.json` and `results/ct_pilot/audit.json`.

## BatchNorm sensitivity: post-hoc diagnostic

After the primary evaluation, the selected parameters and original/adapted BatchNorm buffers were recombined without retraining or checkpoint reselection. These are repeated diagnostic evaluations of the same already-used technical holdout, not independent validation:

| Parameter combination | Pair cosine distance | Between-patient cosine distance | Effective rank |
| --- | ---: | ---: | ---: |
| original | 0.030101 | 0.045886 | 3.663 |
| primary_selected_adaptation | 0.023683 | 0.044336 | 3.711 |
| adapted_weights_original_bn | 0.018408 | 0.030061 | 3.676 |
| original_weights_adapted_bn | 0.049360 | 0.071697 | 3.574 |

Adapted weights with original BatchNorm buffers had lower drift but substantially compressed between-patient angular separation. Original weights with adapted BatchNorm buffers worsened drift. The full selected adaptation balanced the two better under the prespecified validation guard. Weight and BatchNorm effects interact; the headline drift change cannot be assigned to learned weights alone. Rank-local running statistics also limit portability. Plan a new development-only comparison with BatchNorm frozen versus synchronized BatchNorm before using a fresh evaluation cohort. Full results: `results/ct_pilot/posthoc_bn_ablation.json`.

## Integrity and actual learning audit

- All 160 logged loss values and all saved checkpoint tensors were finite.
- All 24 trainable parameter tensors changed; 56,631,270 parameter elements changed. Relative L2 change of the adapted stage was 0.017401.
- No state outside the adapted stage changed. The 24 changed BatchNorm running-statistic buffers inside the adapted stage are expected and separately recorded.
- A representative post-training gradient probe on two training pairs had no missing or nonfinite trainable gradients. This is explicitly not a per-update gradient audit.
- Patient splits were disjoint and all cached-input hashes matched.

`results/ct_pilot/audit.json` records these checks and both checkpoint hashes. The selected checkpoint SHA-256 is `51ee8d8ac69239a05583c78764c4c4786bd619f1ad2fda254864b694b75fd4ec`.

## Files and reproducible commands

Run from the project root with the existing virtual environment:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python -u scripts/ct_pilot.py prepare
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/ct_pilot.py baseline
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 .venv/bin/torchrun --standalone --nproc_per_node=4 scripts/ct_pilot.py train --updates 160 --validate-every 40 --local-batch 2
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/ct_pilot.py evaluate
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/ct_audit.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/ct_ablation.py
```

These commands regenerate/overwrite this pilot's outputs; preserve a run directory first if comparing future experiments. Logs for the completed run are `logs/ct_prepare.log`, `logs/ct_baseline.log`, `logs/ct_train.log`, `logs/ct_evaluate.log`, `logs/ct_audit.log` and `logs/ct_ablation.log`.

A small inference command was also exercised using an audited cached pair:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u scripts/ct_embed.py --cache data/processed/ct_pilot/RIDER-1129164940_00.npz --checkpoint checkpoints/ct_pilot/best.pt --output results/ct_pilot/inference_demo.npy
```

It produces two finite 512-dimensional embeddings and a provenance sidecar. It accepts only this pilot's validated cache format. It does not ingest arbitrary clinical DICOM, output a diagnosis, estimate treatment benefit or establish clinical readiness.

## What this enables next

Retain the original foundation model as the default scientific baseline. This pilot confirms that actual foundation weights can be adapted and audited with public CT data, and shows why reduced repeat-pair drift alone is insufficient. It does not demonstrate a novel biological phenotype, lesion sensitivity or treatment effect. Broader public labels, independent disease-specific quality evaluation and the later comparative clinical cohort are still required; see [STUDY_DESIGN.md](STUDY_DESIGN.md) and [PUBLIC_PILOT_TRAINING.md](PUBLIC_PILOT_TRAINING.md).

## Frozen-BatchNorm development continuation

On 2026-11-14 a separate development run completed 80 optimizer updates on all eight B200 GPUs. `src/lungct/adaptation.py` implements a reusable final-stage encoder adaptation that keeps all foundation modules in evaluation mode while retaining autograd for final-stage weights and BatchNorm affine parameters. Running statistics do not update. `scripts/ct_development.py` verifies input hashes, patient/series ownership, finite gradients on every update, exact parameter synchronization at steps 1/20/40/60/80, unchanged frozen parameters and unchanged buffers on every rank.

Only the original 19 training and six validation patients were used. Test records were inspected for partition ownership, but **test input arrays were never opened and no new test metrics were computed**. Original teacher embeddings were recomputed from the verified base model. Global batches contained 16 distinct training patients, with two reconstruction views each. Learning rate was 2e-6; the paired/teacher/variance objective and 80% variance/angular-separation guards were retained. This is a new development experiment, not an exact optimizer-state continuation of the earlier run.

Validation selected step 80:

| Development validation measurement | Original CT-FM | Frozen-BN adaptation |
| --- | ---: | ---: |
| Within-pair cosine distance | 0.028738 | 0.022179 |
| Between-patient cosine-distance retention | 1.000 | 0.830 |
| Between-patient feature-variance retention | 1.000 | 1.001 |
| Patient retrieval recall@1 | 0.667 | 0.667 |

The 22.8% drift reduction is measured on the same six development patients used for checkpoint selection. It is not independent validation or evidence of pathology preservation. Angular separation still decreased by about 17%; passing an engineering guard does not establish clinical benefit. A new independent disease-specific evaluation remains necessary.

The new checkpoint is `results/ct_development_frozen_bn_20261114/best.pt`; the original pilot checkpoints remain unchanged. Run configuration, complete training log and per-rank audits are next to it in `summary.json`. A training-cache inference check produced two finite 512-dimensional embeddings. Exact execution-source snapshots are in `execution_source/`; later source formatting is recorded separately in `artifact_audit.json`.

To reproduce into a fresh directory:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/torchrun \
  --standalone --nproc_per_node=8 scripts/ct_development.py \
  --run-dir results/ct_development_frozen_bn_new_run \
  --updates 80 --validate-every 20 --local-batch 2 --lr 0.000002
```

Seven CPU regression tests cover normalization/parameter immutability, actual final-stage updates, cache/split rejection, exclusion of test arrays and two-rank gradient equivalence. Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_ct_development.py`.
