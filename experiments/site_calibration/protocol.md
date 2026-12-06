# A fixed feature offset for a new scanner manufacturer

This internal, exploratory transfer experiment tests a practical consequence of the previous manufacturer-offset analysis. Freeze both 16,000-step measurement encoders trained with one manufacturer held out. Reuse the published target-manufacturer adaptation pools, draws and common evaluation examinations from results/fewshot/draws.json. Use the same splits as the earlier encoder fine-tuning experiment.

Fit a separate 512-feature offset for each target manufacturer and body region using paired routine-dose measurement and scanner-image embeddings. Within each calibration examination, average the image-minus-measurement residual across its slabs, then average the resulting vectors across calibration patients with equal weight. Add that single vector to every predicted slab embedding regardless of dose or number of views. Neither the encoder weights nor the offset change during evaluation.

The primary analysis uses ten calibration examinations per region and the supplied reduced-dose measurements of the disjoint common evaluation set. Report all four manufacturer-region groups. Secondary conditions are routine dose, a simulated 2.5% dose and one eighth of the views. Compare the same patients with the unmodified measurement encoder and with the archived ten-examination fine-tuning runs. The latter used the calibration exams from both regions and additional training-manufacturer examples. Use both locked ten-examination draws. For each draw compute feature-mean R² across all held-out slabs and then average the two scores. Report paired percentile intervals from 2,000 within-group patient bootstrap resamples with fixed calibration draws, using identical weights across methods. Also report calibration-size sensitivity for the supplied dose using all archived draws for one, three, five and twenty examinations. Retain all outcomes irrespective of direction.

This evaluates global slab embeddings in the two manufacturers represented in the original cohort. It does not evaluate regional lesion scores or a previously unobserved institution.

## Reproduction and application

Run `.venv/bin/python experiments/site_calibration/evaluate.py` from the project root to regenerate the complete comparison and the archived-draw offsets in `results/site_calibration_v12/`. The latter belong to the specific leave-one-manufacturer-out encoder, manufacturer and region used to fit them.

To fit an offset for another matched encoder and anatomical region, put one routine-dose file per calibration examination in each of two directories, pairing the files by name. Each NPZ contains `z0` in millimetres and `slab` with 512 feature values per position. Use frozen CT-FM embeddings from the corresponding routine-dose scanner images for the references. Apply the result to global slab embeddings from the same measurement encoder and region.

```bash
PYTHONPATH=release/proj2rep .venv/bin/python -m proj2rep feature-offset fit measurement/ reference/ offset.npz
PYTHONPATH=release/proj2rep .venv/bin/python -m proj2rep feature-offset apply offset.npz held_out_scan.npz corrected_slab.npz
```
