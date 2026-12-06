# Does more projection data improve a chest CT encoder?

We continued training the existing single-view chest encoder on 36,736 full-dose detector views from 149 people. The expansion added both more views of the original chest training patients and abdominal scans from new patients. A second run continued training the same checkpoint on the original chest sample for exactly the same number of updates. A third run used only the denser chest sample. Comparing these runs distinguishes the effect of denser chest sampling from the effect of mixing abdominal cases into a fixed training budget. Study protocol

## Cohorts

| Dataset role | People | Views per person | Total views |
|---|---:|---:|---:|
| Chest training, original arm | 69 | 192 | 13,248 |
| Chest training, expanded arm | Same 69 | 384 | 26,496 |
| Abdominal training, expanded arm | 80 | 128 | 10,240 |
| Chest checkpoint selection | 10 | 64 | 640 |
| Full-dose chest evaluation | 20 | 64 | 1,280 |
| Simulated reduced-dose chest evaluation | Same 20 | 64 | 1,280 |
| Full-dose abdominal evaluation | 20 additional | 64 | 1,280 |

The full study contains 41,216 distinct DICOM projection views from 199 people, including 26,048 views acquired for this expansion. The mixed training set contains 1,885,405,184 native detector readings. Each evaluation set includes ten people from each manufacturer. The full-dose chest test is the same previously reported benchmark. The abdominal test is a fresh patient holdout from the same collection and manufacturers. We sampled reduced-dose views independently from the simulated series for each chest test patient. Comparison across dose conditions pairs people but does not align detector angles. Predicting hidden readings in the reduced-dose series tests performance on the noisier measurements themselves. [TCIA dataset and dose simulation](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) · Acquisition receipt and cohort audit

All three continuations started from the 48-epoch chest checkpoint. Each used 1,152 AdamW updates, 128 views per update across four GPUs, a peak learning rate of 0.00008, and the original detector masking and acquisition-axis objectives. We considered the starting weights and four subsequent checkpoints. The sole selection criterion was the lowest mean patient RMSE on the ten validation patients. Every model was scored on identical masks within each evaluation set. Intervals for model differences resample patients within each manufacturer. Control training history · Expanded training history

## Prediction of hidden detector readings

Mean patient RMSE is reported in calibrated line-integral units. Lower values indicate better prediction of the measured samples.

| Evaluation set | Original checkpoint | Extra training on original sample | Double chest views | Double chest views + abdomen |
|---|---:|---:|---:|---:|
| Chest, full dose | 0.104843 | 0.104568 | 0.104522 | 0.104525 |
| Chest, simulated reduced dose | 0.395280 | 0.393952 | 0.393894 | 0.393923 |
| Abdomen, full dose | 0.072479 | 0.072309 | 0.072146 | 0.071897 |

Doubling chest views improved full-dose chest RMSE by 0.000046 over equal training on the original sample (paired 95% interval for the reduction 0.000011 to 0.000077). The additional abdominal scans had little discernible effect on this chest endpoint. The mixed model's RMSE was 0.000003 higher than the dense chest model's (95% interval −0.000025 to 0.000027). On the independent abdominal patients, the mixed model lowered RMSE by a further 0.000249 versus dense chest training (95% interval 0.000159 to 0.000398). Neither expansion showed a clear masked-reading gain over equal extra training on reduced-dose chest views. Patient results and intervals by manufacturer

!Mean patient RMSE differences with manufacturer-stratified paired 95% bootstrap intervals across the three evaluation conditions

The mixed encoder also estimated the acquisition axis more accurately. Its mean absolute errors on full-dose chest, reduced-dose chest and full-dose abdomen were 2.86°, 3.17° and 3.16°, respectively. The original-data continuation scored 3.06°, 3.36° and 3.82°. Acquisition geometry is a scanner endpoint. Per-patient full-dose chest scores · Reduced-dose scores · Abdominal scores

## Synthetic movement and detector roughness

We repeated the original chest experiment with frozen features, fitting each logistic probe on the same 69 chest training patients. In 640 held-out pairs, the classifier distinguished injected row-block shifts from matched rigid shifts with mean patient AUROC 0.702 for the original features, 0.722 for the equal-compute control and 0.731 for the expanded features. Four direct detector-roughness measures scored 0.848. Combining roughness and expanded features scored 0.866, a paired gain of 0.018 with a 95% patient-bootstrap interval of −0.002 to 0.039. The data support keeping the roughness comparator in any follow-up study. The interval leaves the incremental contribution of the learned features uncertain. The injected shifts do not provide a physiological respiratory-motion label. Shift results · Paired uncertainty

## Use a trained checkpoint

The denser chest-only run had the lowest chest validation RMSE (0.076133), followed by the chest-and-abdomen run (0.076150) and the original-data continuation (0.076245). All three selected step 1,152. Use `checkpoints/ctpd_expanded/dense.pt` for the chest-validation winner. The example uses the mixed checkpoint. Chest-only weights · Mixed weights

The importer applies the trained encoder to an as-exported DICOM-CT-PD series. The command writes a 128-feature row per view and preserves native integer measurements and source correction flags in the output bundle. Use a fresh output path.

```bash
.venv/bin/python scripts/ingest_ct_device.py \
  --dicom-dir data/raw/public/ctpd_expanded/C293 \
  --embed-projections --device cuda:0 \
  --projection-checkpoint checkpoints/ctpd_expanded/expanded.pt \
  --output-dir /tmp/ctpd_expanded_c293
```

The held-out C293 replay produced 64 finite embeddings with the expanded weights. All 64 ordered source hashes and the stored array matched the original release. Replay verification

To reproduce the comparison, first obtain the [original chest model and data](CT_PROJECTION_PRETRAINING.md). Run the following commands from the project root in the existing project environment.

```bash
.venv/bin/python scripts/expand_projection_data.py
.venv/bin/python scripts/prepare_projection_dose_test.py
.venv/bin/python scripts/audit_projection_expansion.py
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_expanded_projections.py control
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_expanded_projections.py expanded
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_expanded_projections.py dense
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_expanded_projections.py test --with-dense
.venv/bin/python scripts/probe_projection_shifts.py --expanded-comparison
.venv/bin/python scripts/plot_projection_expansion.py
```

Data courtesy of McCollough, Chen, Holmes, Duan, Yu, Leng and Fletcher, distributed through TCIA under CC BY 4.0 with support from NIBIB EB017095 and EB017185. The measured full-dose exports include scanner corrections. The source does not establish whether motion correction was applied. This study has no reference breathing traces, spirometry or blinded reader interpretations. [Dataset DOI](https://doi.org/10.7937/9npb-2637) · [Clinical study design](CT_PROJECTIONS_MOTION_STUDY.md)
