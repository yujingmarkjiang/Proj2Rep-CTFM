# Learning directly from chest CT detector measurements

The encoder learns to predict hidden detector readings from the visible measurements in a single projection. It also estimates the gantry axis from the readings alone. A new projection produces 128 features without requiring an image reconstruction. The training target is the measurement as exported, including any artifacts in that measurement. Encoder checkpoint · [Model definition](../scripts/projection_encoder.py)

## Data and training

We sampled 15,168 original full-dose chest projection DICOMs from 99 people in the TCIA Low Dose CT Image and Projection Data collection. A deterministic hash selected people within each manufacturer and views within each series. Each person contributed to one split. The views are sparsely sampled across each series, so the model learns within-view patterns. Patient partition · Source instances and checksums

| Role | GE patients | Siemens patients | Views per patient | Total views |
|---|---:|---:|---:|---:|
| Fit weights | 34 | 35 | 192 | 13,248 |
| Select checkpoint | 5 | 5 | 64 | 640 |
| Final test | 10 | 10 | 64 | 1,280 |

Training covered 676,626,432 detector readings. We retained the original integers and interpreted the detector axes according to the publisher’s reference reader. On a separate tensor we applied the per-view linear calibration, divided by eight, and padded outside the physical detector with a validity channel. We applied no spatial resampling, denoising or motion correction to the imported measurements. All sampled series report upstream gain, dark-field, flat-field, bad-pixel, scatter and beam-hardening corrections and a log transform. The archive leaves motion-correction history unknown. [Publisher’s reference reader](https://www.cancerimagingarchive.net/wp-content/uploads/ldct-and-projection-data-ver1-rad-4_Matlab.zip) · Decoded series metadata

The 1.59-million-parameter convolutional encoder and decoder learned a residual over interpolation from the visible perimeter of each hidden region. The four rectangle sizes were 6 × 16, 8 × 24, 10 × 32 and 12 × 40 detector samples. A second loss trained the pooled features to predict the acquisition axis modulo 180° using the gantry angle as a target. Training used four NVIDIA B200 GPUs, bfloat16, AdamW and 4,992 updates across 48 epochs. Epoch 48 had the lowest validation RMSE (0.0765) among checkpoints evaluated every three epochs. Training protocol · Learning curve

## Results on held-out patients

Masked-detector RMSE is in calibrated line-integral units. We averaged squared error equally across views and mask sizes within each patient, took the square root, then averaged across patients. All methods saw the same visible measurements and masks.

| Method | All 20 | GE (10) | Siemens (10) |
|---|---:|---:|---:|
| Trained encoder and decoder | **0.1048** | **0.1540** | **0.0557** |
| Distance-weighted interpolation | 0.1347 | 0.2065 | 0.0630 |
| Vertical interpolation | 0.1415 | 0.2218 | 0.0613 |
| Horizontal interpolation | 0.2348 | 0.2560 | 0.2135 |
| Same network at initialization | 0.1393 | 0.2085 | 0.0701 |

The model reduced mean patient RMSE by 0.0299 versus distance-weighted interpolation, a 22.2% relative improvement. The paired 95% bootstrap interval for that absolute reduction was 0.0251–0.0341, resampling patients within manufacturer. Gantry-axis mean absolute error was 3.13° after training and 45.09° at initialization. Both manufacturers contributed training patients. Transfer to a new manufacturer or independent clinical site remains unmeasured. Test results · Patient scores

## What the movement experiment measured

On 32 native views per person we compared a uniform detector shift with a shift of the same magnitude that reversed direction in blocks of eight detector rows. A common crop excluded boundary-fill cues. We fitted logistic classifiers on the training patients and scored within-patient discrimination on 640 held-out view pairs. Mean AUROC was **0.702** with frozen pretrained features, **0.580** with random encoder features and **0.848** with four direct measures of detector roughness. Simple gradients were the best detector of this injected discontinuity. Actual respiratory movement, COPD and human-reader performance were unmeasured. Testing whether a projection contains disease information that readers miss requires matched reconstructions, blinded reads, independently measured motion and spirometry from the same people. Shift experiment · [Paired clinical study design](CT_PROJECTIONS_MOTION_STUDY.md)

## Produce embeddings from scanner DICOMs

From the repository root, select one supported DICOM-CT-PD series and a fresh output directory. The checkpoint supports the observed 32 × 888, 64 × 888 and 64 × 736 detector layouts and expects log-transformed measurements with finite calibration. For a mixed export, supply the series UID with `--series-uid`.

```bash
.venv/bin/python scripts/ingest_ct_device.py \
  --dicom-dir data/raw/public/ctpd_pretrain_v1/C293 \
  --embed-projections --device cuda:0 \
  --output-dir /tmp/copd_c293_embeddings
```

`stored_samples.npy` contains the decoded integers in stored DICOM layout. Row *i* in `projection_embeddings.npy` corresponds to plane *i* in `manifest.json`, which records the original DICOM hash, calibration, geometry, correction flags and output checksums. The C293 replay matched all 3,637,248 stored readings exactly to the 64 original DICOMs and produced 64 finite 128-feature vectors. The first two views gave CPU/GPU cosine similarities above 0.99999. Replay audit · Example output manifest

## Reproduce the experiment

The acquisition script uses the public TCIA NBIA API. In a fresh checkout with the project environment and four CUDA GPUs, run the following from the project root. Fitting writes the selected checkpoint and the downstream commands write the evaluation artifacts.

```bash
.venv/bin/python scripts/acquire_projection_training.py
.venv/bin/python scripts/prepare_projection_training.py
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_projection_encoder.py fit
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_projection_encoder.py test
.venv/bin/python scripts/probe_projection_shifts.py
```

Projection data courtesy of McCollough, Chen, Holmes, Duan, Yu, Leng and Fletcher (2020), distributed by TCIA under CC BY 4.0. The collection acknowledges NIBIB grants EB017095 and EB017185. [Dataset DOI](https://doi.org/10.7937/9npb-2637) · [TCIA collection](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/)
