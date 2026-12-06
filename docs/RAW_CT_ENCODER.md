# A raw-CT encoder that outputs the image encoder's embeddings

> **Status, 2026-11-29.** This file is the record of the early versions (up to version 8, 23 November). The model of record is now version 12 (`checkpoints/raw_encoder_v12`: the version 11 recipe with 16,000 encoder steps; denoiser `sinogram_denoiser_v3`); its design, results and every later decision are in `docs/RAW_CT_STUDY_DESIGN.md`, and the manuscript is in `manuscript/`. The public package is `release/proj2rep/` with the pretrained all-data model in `release/proj2rep_weights/`. Numbers below are kept as they were measured at the time and are superseded where the study design file reports a later version.

Run 2026-11-20. The goal is an encoder for CT detector measurements whose output lies in the same feature space as an image encoder, so that a downstream model can be trained on either input, or on both.

**Result.** On held-out chest patients the encoder reproduces 94% of the variance of the image encoder's slab embeddings (93% from one-tenth-dose measurements), and retrieves the matching slab 86% of the time. Probes trained on both encoders' embeddings work equally on raw and image inputs. At one-tenth dose the raw encoder is closer to the routine-dose image embedding than the standard route (low-dose image through the frozen image encoder), but an image network trained the same way is closer still.

Later the same day (sections "Why raw is still behind images" onward):

- **Dose no longer costs anything.** With a noise-reduction network on the measurements, agreement at one-tenth dose equals agreement at routine dose: 0.947 and 0.943, the best chest results so far (`raw_encoder_v2_denoised_long`). On the 50 patients with low-dose images it reaches 0.940, against 0.950 for the image control; the intervals overlap.
- **The remaining gap to images is reconstruction, not noise.** Without the denoiser and trained on identical patients and dose, raw reaches 0.920 and the image control 0.950.
- **Other encoders.** A raw-to-image network lets any image encoder read raw data. At one-tenth dose it beats the scanner's own low-dose image for three of four encoders tested (CT-FM, GLINT, NV-Reason; not RadFinder).
- **Other anatomy.** A chest-trained encoder fails on abdomen (0.05). One encoder trained on chest and abdomen, with a measurement denoiser applied to both doses, reaches 0.942 on chest and 0.889 on abdomen (0.943 and 0.903 at the collection's low dose: 10% of routine for chest, 25% for abdomen). It is the release model.

## Data and target

- 99 chest patients of the TCIA LDCT-and-Projection-data collection (50 Siemens, 49 GE), as in [the raw-versus-image comparison](RAW_VS_IMAGE_CT.md). Every patient has routine-dose images, routine-dose measurements and simulated one-tenth-dose measurements; 50 Siemens patients also have low-dose images.
- **Image encoder (teacher):** the frozen CT-FM encoder on the scanner's routine-dose slices of a 36 mm slab (24 × 256 × 256, HU clipped to [−1024, 2048]). Output: a 512-feature slab embedding and a 4 × 4 grid of regional embeddings.
- **Evaluation:** five patient folds; every patient is encoded by a model that never saw them. Slabs on a 12 mm grid (2,413 slabs). Intervals are patient bootstraps.

## Versions

| Version | Raw input to the network | Network |
|---|---|---|
| 1 | One gantry rotation of the sinogram, resized to a fixed shape | 3D residual network from scratch, 6,000 steps |
| 2 | Analytic back-projection of the measurements onto the patient grid | CT-FM weights, fine-tuned, 3,000 steps |
| 2, long | Same | Same, 8,000 steps |
| 3, split-view | Two back-projections, from even and odd views (independent noise) | Same, 3,000 steps |
| Control | The scanner's own low-dose images (50 patients) | Same as version 2 |

The back-projection (`scripts/raw_backproject.py`) uses only acquisition geometry: a fan-beam ramp filter, then for each slice the one rotation of views nearest to it. It does not use the vendor's reconstruction. One geometric convention per vendor was calibrated on three patients each; head-first patients are handled by mirroring. Against the scanner images its median correlation is 0.98 (Siemens) and 0.92 (GE); the lowest are about 0.78–0.80.

From version 2 on, training covers a continuous dose range (routine-dose data plus 0 to 1.3 times the one-tenth-dose noise) and random field of view (zoom 0.8–1.2, shift, mirroring) applied to both encoders' inputs.

## Agreement with the image encoder (held-out patients)

| | Variance explained, routine dose | Variance explained, one-tenth dose | Retrieves own slab | Retrieves own patient |
|---|---:|---:|---:|---:|
| Position and vendor only | 0.666 | — | 1% | 2% |
| Version 1 | 0.784 | 0.784 | 9% | 17% |
| Version 2 | 0.928 | 0.915 | 83% | 96% |
| Version 2, long | 0.940 (0.934, 0.945) | 0.930 (0.925, 0.935) | 86% | 97% |
| Version 3, split-view | 0.927 | 0.915 | 82% | 96% |

- Version 1 fitted its training patients (about 97%) but on new patients added little beyond slab position.
- Version 2 is about equal on GE (0.914) and Siemens (0.923).
- In version 2 the training error equals the held-out error, so it is not over-fitted; longer training helped modestly.
- The split-view input did not help. Back-projecting every native view instead of averages of four was tested on six patients and did not improve agreement with the scanner image (0.926 → 0.927 GE, 0.981 → 0.984 Siemens), so it was not pursued.

## One-tenth dose, 50 patients with low-dose images

Variance of the routine-dose image embedding explained by each one-tenth-dose input:

| Input | Variance explained |
|---|---:|
| Low-dose scanner image, frozen image encoder | 0.782 |
| Raw measurements, version 2 | 0.908 |
| Raw measurements, version 2 long | 0.924 |
| Low-dose scanner image, network trained as in version 2 (control) | 0.950 |

Version 2 long exceeds the frozen route by 0.141 (0.125, 0.161). The control is higher still. The control was trained and tested on one vendor at one dose, whereas the raw encoder covers both vendors and a dose range, so the comparison is not exactly like for like.

## Downstream probes trained on both encoders' embeddings (version 2 long)

Logistic probes on frozen embeddings, cross-fitted on the same folds (AUROC).

| Probe | Image, routine dose | Raw, routine dose | Raw, one-tenth dose | Low-dose image (50 patients) |
|---|---:|---:|---:|---:|
| Sex, per patient | 0.929 | 0.920 | 0.918 | 0.838 |
| Nodule in slab | 0.672 | 0.681 | 0.668 | 0.563 |

- Sex: raw minus image −0.009 (−0.041, +0.022). A probe trained on image embeddings alone transfers to raw embeddings at 0.898.
- Nodule: all values are near the position-only baseline (0.661), so this task does not separate the encoders. At one-tenth dose raw minus low-dose image is +0.093 (+0.033, +0.158) in the 50 patients.

## Encoding from measurements alone

`scripts/encode_raw_ct.py` uses no scanner image. The grid is fixed in advance: a 370 mm field of view centred on the rotation axis. Table direction and left-right orientation follow from manufacturer and patient position; that rule matched all 99 patients (GE head-first does not occur and is untested).

Held-out patients, version 2 long. The reference is the image encoder applied to the scanner image resampled onto the same fixed grid.

| | Variance explained, routine dose | One-tenth dose | Retrieves own slab | Sex probe, raw / image |
|---|---:|---:|---:|---:|
| Scanner's own grid (for comparison) | 0.940 | 0.930 | 86% | 0.920 / 0.929 |
| Fixed grid | 0.842 (0.809, 0.870) | 0.826 | 60% | 0.948 / 0.947 |
| Fixed grid, raw data blanked where the scanner image has none (diagnostic) | 0.909 (0.899, 0.916) | 0.893 | 73% | 0.941 / 0.939 |

Error (share of variance) by the field of view the scanner used:

| Scanner field of view | Patients | Fixed grid | Diagnostic |
|---|---:|---:|---:|
| Under 340 mm | 32 | 0.329 | 0.093 |
| 340–370 mm | 18 | 0.124 | 0.119 |
| Above 370 mm | 49 | 0.069 | 0.081 |

- The loss of agreement on the fixed grid is in scans made with a tight field of view. There the scanner image is blank outside its own field of view, while the measurements show arms and table. Blanking the same region in the back-projection removes most of the gap, so the disagreement is largely in the reference, not in the encoder.
- The diagnostic uses the scanner's field of view and is not part of the raw-only path.
- Downstream, raw-only embeddings and image embeddings on the same grid give the same sex probe result (0.948 and 0.947).

Two things that did not help:

- Retraining with wider field-of-view augmentation (zoom 0.7–1.4, double the shift; `raw_encoder_v2_wide`): 0.940 on the scanner grid and 0.840 on the fixed grid, both unchanged.
- Choosing the field of view from the body outline in a coarse back-projection (`--auto`): it predicted the operator's choice with a mean error of 23 mm, against 29 mm for the fixed grid, because the outline includes the arms. It is off by default.

## Why raw is still behind images

Three checks on chest, all on held-out patients.

**Like for like.** The image control was trained on the 50 patients with low-dose images at one dose. A raw encoder trained on exactly those patients and that dose (`raw_encoder_v2_matched`) reaches 0.920 (0.903, 0.930) against the control's 0.950 (0.939, 0.957). The gap is real and is not explained by the broader training of the main raw encoder.

**Noise reduction on the measurements** (`scripts/train_sinogram_denoiser.py`). A small 3D network over view, detector row and detector column maps reduced-dose line integrals to the routine-dose ones. On held-out patients the error of the one-tenth-dose back-projection against the routine-dose back-projection falls from 225 to 69 HU (Siemens) and from 467 to 160 HU (GE). An encoder trained with this input (`raw_encoder_v2_denoised`, 3,000 steps):

| | Routine dose | One-tenth dose | One-tenth dose, 50 patients |
|---|---:|---:|---:|
| Version 2 (3,000 steps) | 0.928 | 0.915 | 0.908 |
| Version 2 with denoised measurements | 0.931 (0.925, 0.936) | 0.936 (0.930, 0.940) | 0.928 (0.916, 0.936) |
| Version 2 long (8,000 steps) | 0.940 | 0.930 | 0.924 |
| Version 2 long with denoised measurements | 0.943 (0.937, 0.948) | 0.947 (0.942, 0.951) | 0.940 (0.930, 0.947) |
| Image control | — | — | 0.950 |

Dose now costs nothing, and the longer schedule brings one-tenth-dose raw data to within 0.010 of the image control (0.940 against 0.950). The result stays at the routine-dose level, about 0.94; what is left is the difference between the simple back-projection and the scanner's reconstruction. The denoiser is chest-only and is not part of the release encoder.

**Reconstruction network and encoder trained together at full resolution** (`scripts/train_raw_encoder_v4.py`). This did not help: 0.71 on three folds. It saw one sixth of the training slabs of version 2 (one slab per forward pass at 512 × 512), and its normalisation layers behave differently in training and in use at that batch size. It was stopped.

## Raw-to-image network: any image encoder can read raw CT

`scripts/train_raw_to_image.py` maps the full-resolution back-projection to the scanner's routine-dose image (a 3D residual U-Net, 4.7 million parameters, five folds). The output is an ordinary CT volume, so frozen image encoders are applied to it unchanged.

- **Version 1** is trained on pixel error only. Mean absolute error against the scanner image is 44 HU at routine dose and 48 HU at one-tenth dose (the plain back-projection: 91 and 252 HU).
- **Version 2** adds a feature loss through the frozen CT-FM encoder. Pixel error is about the same (45 and 51 HU).

Variance of each encoder's embedding of the routine-dose scanner image explained by a one-tenth-dose input (held-out, the 50 patients with low-dose images; `scripts/raw_to_image_encoders.py`). CT-FM is scored per slab, the others per whole volume.

| Encoder | Scanner's low-dose image | Plain back-projection | Raw-to-image, version 1 | Raw-to-image, version 2 |
|---|---:|---:|---:|---:|
| CT-FM (used in the feature loss of version 2) | 0.782 | 0.730 | 0.643 | 0.813 |
| GLINT | 0.266 | 0.125 | 0.565 | 0.451 |
| NV-Reason | 0.477 | 0.378 | 0.909 | 0.835 |
| RadFinder | 0.476 | 0.263 | 0.290 | 0.394 |

From routine-dose measurements, all 99 patients: CT-FM 0.746 (version 1) and 0.894 (version 2); GLINT 0.746 and 0.683; NV-Reason 0.926 and 0.905; RadFinder 0.647 and 0.506.

- Version 2 beats the scanner's low-dose image for CT-FM (+0.031; 0.004, 0.060), GLINT and NV-Reason, and is below it for RadFinder. GLINT, NV-Reason and RadFinder were not used in training.
- The feature loss moves the output toward what CT-FM expects at some cost to the other encoders; version 1 is better for GLINT and NV-Reason. Neither version is best everywhere.
- Frozen encoders are sensitive to image texture. Pixel-accurate but smooth images (version 1) score 0.64–0.75 with CT-FM, below the scanner's noisy low-dose image.
- For CT-FM the dedicated encoder above (0.93–0.94) remains much closer than this route (0.81–0.89).
- The three DALE encoders gave no usable agreement for any input, including the scanner's own low-dose image against its routine-dose image (variance explained below zero), so they cannot be assessed this way.

## Abdomen

**Dose levels.** The collection's simulated low-dose scan is 10% of routine dose for chest and 25% for abdomen (collection documentation; the noise added to the abdomen scans is correspondingly smaller in our own check). "Low dose" in this section means the supplied level for each region. An earlier version of this section called both one-tenth.

The abdomen scans of the same collection were added: 100 patients (50 GE, 50 Siemens on a scanner model absent from the chest set), 5 mm slices every 3 mm. One patient (L049) has an incomplete low-dose series at the provider and is excluded, leaving 99. The back-projection uses the chest geometry rules unchanged, now averaged over the scanner's slice thickness; its correlation with the scanner images is 0.96–1.00 on the patients checked.

Variance of the image encoder's embedding explained, held-out patients (`scripts/raw_encoder_by_group.py`):

| Model | Chest, routine | Chest, low dose | Abdomen, routine | Abdomen, low dose |
|---|---:|---:|---:|---:|
| Chest only (version 2 long) | 0.940 | 0.930 | 0.054 | 0.026 |
| Chest and abdomen (`raw_encoder_v5_chest_abdomen`, 8,000 steps) | 0.938 (0.932, 0.942) | 0.925 (0.920, 0.930) | 0.873 (0.860, 0.882) | 0.852 (0.820, 0.871) |
| + low-dose measurements denoised (`raw_encoder_v6_denoised`) | 0.940 (0.935, 0.944) | 0.943 (0.939, 0.946) | 0.862 (0.846, 0.874) | 0.892 (0.859, 0.910) |
| + routine-dose measurements denoised too (`raw_encoder_v7_denoised_both`, release) | 0.942 (0.936, 0.946) | 0.943 (0.939, 0.945) | 0.889 (0.877, 0.898) | 0.903 (0.868, 0.921) |

- The chest-only encoder does not transfer to abdomen. Training on both costs chest nothing.
- The denoiser (`sinogram_denoiser_v2`) is trained on chest and abdomen measurements; each fold's encoder uses the denoiser of the same fold, so held-out patients are new to both.
- Denoising only the low-dose scans helped low dose but not routine dose. On Siemens abdomen the untouched routine-dose input scored 0.811, below the denoised low-dose input (0.884). Denoising the routine-dose scans as well raised it to 0.860.
- Release model, abdomen by manufacturer: GE 0.885 routine and 0.857 low dose; Siemens 0.860 and 0.901. Slab retrieval is 65% on abdomen and 88% on chest (58% and 86% without the denoiser).
- Without the denoiser, abdomen by manufacturer was GE 0.884, Siemens 0.830.
- On the 49 abdomen patients with low-dose images, the release model at low dose reaches 0.901 (0.885, 0.910), above the scanner's low-dose image through the frozen encoder, 0.846 (0.816, 0.864). Without the denoiser raw reached 0.821, below the image.
- Sex probe trained on both encoders, both regions (198 patients), release model: image 0.927, raw 0.933, raw at low dose 0.930.
- The release model was run from measurements alone on one chest and one abdomen patient at low dose (`encode C012`, `encode L004 --thickness 5 --spacing 3`); the command denoises the measurements first. This is a check that the command works, not an evaluation: the release model has seen both patients.

## Limits

- The dedicated encoder copies one image encoder (CT-FM). Other encoders are served by the raw-to-image network, with lower agreement.
- Two body regions (chest, abdomen), three scanner models, 198 patients. Head scans are not offered by the archive's download service. A new region or scanner needs training data: the chest model failed on abdomen.
- The raw-to-image network is trained on chest only.
- The release encoder expects denoised measurements; `--no-denoise` is for the earlier checkpoints.
- Distillation cannot make the raw encoder better than the image encoder at routine dose; it can only match it.
- On the fixed raw-only grid, agreement with the image encoder can only be checked where the scanner image has data; outside it there is no reference.
- Low-dose data are simulated, and low-dose images exist only for Siemens.
- Sex is a convenience label, not a clinical outcome.

## Files

- `scripts/raw_backproject.py`: calibration and back-projection.
- `scripts/train_raw_encoder.py` (version 1), `scripts/train_raw_encoder_v2.py` (version 2, split-view, control).
- `scripts/encode_raw_ct.py`: `encode PATIENT --dose full|low --output file.npz` from measurements alone (add `--thickness 5 --spacing 3` for abdomen-style slices); `validate --fold F` for the check above.
- `scripts/train_sinogram_denoiser.py` (`train`, `apply`), `scripts/train_raw_to_image.py` (`train`, `apply`), `scripts/raw_to_image_encoders.py` and `scripts/run_raw_to_image_eval.sh` (all encoders on restored volumes), `scripts/train_raw_encoder_v4.py` (joint training, not pursued), `scripts/raw_encoder_by_group.py`.
- Abdomen data: `scripts/download_projection_full.py --body ABDOMEN`, then `convert_projection_full.py`, `prepare_raw_vs_image.py`, `raw_backproject.py build`.
- `scripts/evaluate_raw_encoder.py <results folder>`.
- Results: `results/raw_encoder_v1`, `raw_encoder_v2`, `raw_encoder_v2_long`, `raw_encoder_v3_split`, `raw_encoder_v2_image_control`, `raw_encoder_v2_wide`, and the raw-only checks `raw_encoder_v2_long_rawonly`, `raw_encoder_v2_long_rawonly_masked`, `raw_encoder_v2_wide_rawonly` (each with `summary.json`).
- More results: `raw_encoder_v2_matched`, `raw_encoder_v2_denoised`, `sinogram_denoiser_v1`, `raw_to_image_v1`, `raw_to_image_v2` (each with `encoder_agreement.json`), `raw_encoder_v2_long_on_L`, `raw_encoder_v5_chest_abdomen`, `raw_encoder_v6_denoised`, `raw_encoder_v7_denoised_both` (each with `by_group.json`), `sinogram_denoiser_v2`, `raw_encoder_v4`.
- Checkpoints: `checkpoints/raw_encoder_v7_denoised_both/all.pt` is the release encoder and `checkpoints/sinogram_denoiser_v2/fold-1.pt` its denoiser, both trained on all 198 chest and abdomen patients; `raw_encoder_v5_chest_abdomen` is the previous release without a denoiser. The release encoder has no held-out evaluation of its own (the fold models `fold*.pt` do). `checkpoints/raw_encoder_v2_long` is the chest-only model. `checkpoints/raw_to_image_v2/fold*.pt` and `checkpoints/sinogram_denoiser_v1/fold*.pt` are the fold models of the two new networks.
