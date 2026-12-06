# Pretrained spirometry encoder

This research model turns acceptable pre-bronchodilator maneuvers into a 192-number patient embedding. The same frozen encoder supports a lung-function readout and a post-bronchodilator obstruction head. The earlier waveform ensemble remains the project reference for obstruction. The new encoder's strongest result is learning to recognize repeat maneuvers from a person whose recordings were held out of fitting.

## Data and training

| Use | People | Maneuvers | Source |
|---|---:|---:|---|
| Encoder fitting | 19,608 | 110,879 | NHANES III, 1988–1994 |
| Encoder fitting | 5,122 | 23,265 | NHANES 2007–08 |
| Encoder checkpoint monitoring | 1,301 | 7,108 | Separate people from the same two releases |
| Obstruction head fitting | 366 | One supervised outcome per person | NHANES 2007–08, ages 18–79 |
| Lung-function readout fitting | 5,424 | One set of reference measurements per person | NHANES 2007–08, A/B baseline spirometry |
| Obstruction evaluation | 233 and 171 | One outcome per person | NHANES 2009–10 and 2011–12, ages 40–79 |

The counts describe different modeling tasks and overlap across rows. The younger adult expansion added 113 people to the 253 previously used for obstruction fitting. Every bronchodilator-selected 2007–08 participant was excluded from both encoder fitting and checkpoint monitoring. Both later survey cycles were excluded from all fitting. Historical project runs evaluated these cycles previously. Participant ledger · [CDC NHANES III release and documentation](https://wwwn.cdc.gov/nchs/nhanes/nhanes3/datafiles.aspx) · [Modern waveform codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles/SPXRAW_E.htm)

Each maneuver supplies 128 samples for each of three traces. The traces describe flow over time, volume over time and flow against expired-volume fraction. The time grid concentrates samples near expiration onset. The historical parser uses the first 1,525 samples, where the sampling interval is 10 ms. It removes computer-flagged cough or large extrapolation, technician deletion flags and extra breaths. It estimates a BTPS correction from temperature and barometric pressure. Two leading values after the historical MMEF column were excluded from the sample train based on the distributed CSV layout. Across 116,781 accepted historical maneuvers, derived expiratory volume correlated 0.999 with the released FVC, with a median absolute difference of 0.101 L. Modern records use the released BTPS factor and acceptable pre-bronchodilator maneuvers. Historical preparation receipt · [Preprocessing code](../scripts/prepare_spiro_pretraining.py)

The six-layer, six-head transformer has 2.68 million encoder parameters. It reconstructs randomly masked patches and matches independently masked maneuvers from the same person within a batch. For a participant with one usable maneuver the two masked views share its source. Each training participant contributed one pair per epoch. Training ran for 32 epochs and 1,536 AdamW updates on four B200s. A fixed, patient-disjoint monitoring set selected epoch 31. On that set, within-batch matching accuracy rose from 2.8% at initialization to 61.2%, and masked mean squared error fell from 0.808 to 0.00109 in the scaled input units. The monitoring set informed checkpoint selection. Learning curve · Checkpoint and replay audit

## Downstream results

The expanded head combines learned waveform features, prior clinical and waveform inputs, and new features describing expiration timing, concavity, late emptying and between-maneuver variation. Optional clinical inputs include exhaled nitric oxide in ppb, history of asthma, chronic cough, chronic phlegm and wheeze. NHANES schedules nitric oxide measurement before spirometry. Missing answers are retained as missing. The comparison without embeddings uses the same 366 patients, the same other features, and the same three head types and weights. The combined model gives equal weight to the earlier curve ensemble and the expanded head, fixed before replay. [CDC procedure manual](https://wwwn.cdc.gov/nchs/data/nhanes/public/2011/manuals/Respiratory_Health_ENO_Procedures_Manual.pdf) · Nine downloaded table receipts · Frozen configuration

| Obstruction predictor | 2009–10 Brier ↓ | AUROC ↑ | 2011–12 Brier ↓ | AUROC ↑ |
|---|---:|---:|---:|---:|
| Previous waveform model | 0.11025 | 0.9226 | 0.13080 | 0.8938 |
| Expanded head with embeddings | 0.11246 | 0.9189 | 0.13271 | 0.8883 |
| Expanded head without embeddings | 0.11187 | 0.9193 | 0.13354 | 0.8883 |
| Prespecified combined model | 0.11075 | 0.9213 | 0.13083 | 0.8924 |

On the temporal test the combined model's Brier difference against the previous model was +0.00003, with a paired patient-bootstrap 95% interval of −0.00409 to +0.00420. Adding learned embeddings to the expanded head changed test Brier by −0.00083 and validation Brier by +0.00059. These results leave the incremental value for measured post-bronchodilator obstruction uncertain. Validation results · Temporal test

A separate linear readout recovered baseline physiology from the embedding alone. On 5,531 people from 2011–12, mean absolute errors were 66 mL for FEV1, 80 mL for FVC and 0.0120 for FEV1/FVC. The identical randomly initialized architecture with its own trained linear readout achieved 51 mL, 62 mL and 0.0125. Engineered shape features achieved 87 mL, 51 mL and 0.0158. Baseline physiology is measurable from the same waveforms, so this experiment measures information retained in the representation. Disease generalization and clinical use require separate evidence. All probe results, including 2009–10

## Use the encoder

From the project root, export an embedding and estimate baseline lung function using raw maneuvers alone.

```bash
.venv/bin/python scripts/predict_spiro_encoder.py \
  --curve-json results/spiro_encoder_v1/demo_pre_curves.json \
  --device cuda:0 --embedding-output /tmp/spirometry_embedding.npy
```

For post-bronchodilator obstruction research, add `--record-json results/spiro_encoder_v1/demo_record.json`. The optional `airway` object accepts the five baseline measurements listed above. Binary values are 0, 1 or null. Use `--device cpu` for CPU inference. The example contains acceptable and rejected pre-bronchodilator maneuvers from one public validation participant. Raw-input and cached-batch probabilities agreed within 0.000001. Example input · Example outputs · Encoder weights

## Reproduce

Use a separate project copy with the earlier waveform ensemble, its dependencies and the CDC 2007–2012 clinical records. The preparation scripts check downloaded archives and respiratory tables. The historical archive requires Info-ZIP. The commands write the experiment's versioned artifacts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
.venv/bin/python scripts/prepare_spiro_pretraining.py
.venv/bin/python scripts/prepare_spiro_transfer.py
NCCL_IB_DISABLE=1 .venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_spiro_encoder.py
for s in E F G; do
  .venv/bin/python scripts/embed_spiro.py --cycle "$s" --device cuda:0
  .venv/bin/python scripts/embed_spiro.py --cycle "$s" --device cuda:0 --random
done
.venv/bin/python scripts/train_spiro_transfer.py lock
.venv/bin/python scripts/train_spiro_transfer.py evaluate
.venv/bin/python scripts/evaluate_spiro_probes.py
```
