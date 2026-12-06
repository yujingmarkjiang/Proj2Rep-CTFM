# Do CT detector measurements serve a model better than reconstructed images?

Run 2026-11-19. This is the first test in the project where the same patients, labels and network are given either the raw detector measurements or the images reconstructed from them.

**Result: no consistent advantage for either input.** The direction changed with the task and with the training data. At 50 to 99 patients, most differences have intervals that include zero, and the two that do not point in opposite directions.

## Data

All chest scans in the TCIA LDCT-and-Projection-data collection: 99 patients (50 Siemens, 49 GE), each with routine-dose images and projections and simulated one-tenth-dose projections. Low-dose images exist only for the 50 Siemens patients. A thoracic radiologist marked 101 nodules in 52 patients on the routine-dose images. Sex comes from the DICOM header (41 women).

347 series were downloaded and every file was checked against the provider's MD5 list. Conversion to arrays is lossless. Projection and image table positions share one frame up to a sign set by patient orientation; four scans have images that extend past the projection data and those slabs are excluded from both arms.

## Design

- Each scan is cut into 36 mm slabs on a 12 mm grid.
- **Image arm:** the reconstructed slices in the slab, 24 × 512 × 512.
- **Projection arm:** one gantry rotation of line integrals centred on the same table position, ordered by gantry angle, averaged over four consecutive views, 288 × 64 × 736. No reconstruction or detector-plane filtering.
- Both arms use the same 18.8-million-parameter 3D residual network, trained from scratch for 2,500 steps with the same schedule, augmentation (table jitter and mirroring) and patient folds.
- **Targets:** a marked nodule within 12 mm of the slab centre (slabs 12 to 24 mm from a nodule are not scored), and patient sex.
- Five patient folds stratified by vendor, sex and nodule status; three seeds, scores averaged; 2,000 patient-bootstrap resamples.
- **Position baseline:** a logistic model that sees only where the slab lies along the scan and the scanner vendor.

## Results

Trained on routine dose, 99 patients (AUROC; difference is projection minus image):

| Test | Projection | Image | Position only | Difference (95% CI) |
|---|---:|---:|---:|---:|
| Nodule, slab level, routine dose | 0.597 | 0.595 | 0.661 | +0.002 (−0.077, +0.086) |
| Sex, patient level, routine dose | 0.816 | 0.891 | 0.535 | −0.075 (−0.175, +0.022) |
| Sex, patient level, low dose, 50 patients | 0.651 | 0.630 | 0.505 | +0.021 (−0.180, +0.218) |

Trained on low dose, the 50 patients with low-dose images:

| Test | Projection | Image | Position only | Difference (95% CI) |
|---|---:|---:|---:|---:|
| Nodule, slab level, low dose | 0.695 | 0.563 | 0.579 | +0.132 (+0.007, +0.259) |
| Nodule, patient level, low dose | 0.624 | 0.498 | 0.518 | +0.126 (−0.058, +0.319) |
| Sex, patient level, low dose | 0.505 | 0.735 | 0.506 | −0.231 (−0.443, −0.005) |

What these show:

- **Nodules, 99 patients:** neither arm beat the position baseline. The task could not separate the arms.
- **Nodules, 50 patients trained on low dose:** the projection arm beat both the image arm and the position baseline at slab level (projection minus position +0.115, 95% CI +0.001 to +0.211). The interval nearly touches zero, the patient-level difference is not distinguishable from zero, and the same arm showed nothing in the larger 99-patient run.
- **Sex:** images were ahead at routine dose and clearly ahead when trained on low dose, where the projection arm was at chance.
- **Dose shift:** for models trained on routine dose and tested on the same 50 patients at one-tenth dose, the projection model's patient-level sex AUROC changed by −0.006 (−0.028, +0.013) and the image model's by −0.131 (−0.231, −0.035). View averaging leaves little added noise in the projection input, whereas image noise roughly tripled. This is robustness to an unseen dose, not an advantage at low dose: an image model trained on low-dose images reached 0.735.

## Limits

- 99 patients (50 for anything involving low-dose images, all Siemens) can only detect large differences. Twelve or more comparisons were made; the two intervals excluding zero point in opposite directions.
- The nodule reference standard was read from the routine-dose images, which favours the image arm.
- Networks were trained from scratch. No pretrained encoder was used in either arm, and the generic 3D network is not designed for sinogram geometry.
- One rotation of projections and a 36 mm image slab cover similar but not identical tissue.
- The low dose is simulated by the data provider.
- Sex is an information probe, not a clinical outcome.

## Reproduce

```bash
python scripts/download_projection_full.py --workers 96
python scripts/convert_projection_full.py --workers 64
python scripts/prepare_raw_vs_image.py
python scripts/run_raw_vs_image.py --per-gpu 2
python scripts/run_raw_vs_image.py --per-gpu 3 --train-dose low
cd scripts && python evaluate_raw_vs_image.py && python evaluate_raw_vs_image.py low
```

Results: `results/raw_vs_image_v1/summary.json`, `results/raw_vs_image_v1/sex_dose_shift.json`, `results/raw_vs_image_lowtrain_v1/summary.json`. The dose-shift table was computed by an inline analysis and is stored as JSON only; it has no script yet.
