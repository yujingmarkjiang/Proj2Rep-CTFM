# Fixed-layout pretrained trajectory model

The V3 encoder fixes both the forward batch at eight rows and the text tensor at 256 positions. It right-pads text IDs and masks; a partial batch duplicates its final record and discards the extra outputs. Intake retains V2's validated baseline numeric serialization and continues to discard supplied text and outcomes. The checkpoint pins the V3 encoder source, reused V2 intake source and frozen parent checkpoint hashes.

This resolves the observed BF16 shape sensitivity. The earlier variable-layout caches could differ from single-record inference despite identical parent weights. Repeating a record eight times alone did not fix every row. With V3, an actual pretrained GPU test reproduced features, slopes and COPD logits exactly across heterogeneous batches, duplicate batches and single-record intake for eight cases spanning OSIC, COMET, NHANES and TCGA. A second audit reproduced all 65 training and 29 validation common-cache rows exactly, with maximum and RMSE differences of zero. All 832 study prompts are at most 212 tokens, leaving padding zeros in every supported study input.

All eight B200 GPUs completed a fresh 200-epoch, 2,800-update curve-head run in 28.85 seconds after loading the parent. No early stopping was used. Every rank's frozen parent hash remained identical and the eight final curve-head hashes matched. Source checkpoints, V1/V2 modules, prior caches, prior measurements and original split files remain preserved.

| Patient-weighted FVC metric | Fixed-layout frozen parent | Fit-selected curve, epoch 198 |
| --- | ---: | ---: |
| Training MAE | 90.99 mL | 25.94 mL |
| Training RMSE | 129.57 mL | 61.54 mL |
| Validation MAE | 184.74 mL | 200.49 mL |
| Validation RMSE | 266.16 mL | 279.80 mL |

The bounded nodal head again improves fitting, without improving validation. The validation-selected checkpoint is epoch 0. Sparse COMET observations can be almost memorized; these training results do not establish clinical accuracy. COPD outputs remain exactly fixed across all 201 V3 evaluations: training AUROC 1.0, validation AUROC 0.84898. V3 and the archived V2 numerical protocols have separate measured classifier results.

The shared Qwen model and task layers contain 1,723,674,762 unique parameters, including the new 133,444-parameter curve head. The saved curve file is 534,064 bytes and refers to its SHA-pinned parent. Upstream CT encoder sizes are accounted for separately by the deployment inventory. The four residual levels remain anchored to zero at baseline, numerically bounded to ±2 liters and supported by knots through one year; later forecasts are unsupported extrapolation.

The new common clinical caches use the same frozen parent with CT explicitly absent for 65 training and 29 validation OSIC patients. This gives all image-fusion arms a matched clinical representation. Their actual missing-CT masks, ordered IDs, input source hashes, cache hashes and parent hashes are recorded under `results/multi_encoder_common_v3/receipt.json`.

Artifacts: summary, training audit, training curves, fixed-layout preflight, all-patient runtime parity, prompt lengths, [V3 module](../src/lungct/flexible_trajectory_v3.py), [configuration](../configs/flexible_trajectory_v3.json). Only existing training and validation records were opened. Independent clinical generalization and new uncertainty calibration remain unestablished.
