# Expanded real-label training

The shared pretrained model was warm-started from the deliberately fitted capacity checkpoint and trained on **570 patients**, adding **73 COMET IPF patients** with real future FVC labels and **179 TCGA patients** with recorded post-bronchodilator obstruction labels. No synthetic target labels or invented CT images were added.

The training cohort comprises 138 fibrosis patients (65 OSIC +73 COMET) and 432 obstruction patients (253 NHANES +179 TCGA). The prior 262 validation patients remain separate. All 100 epochs and 1400 optimizer updates completed on eight GPUs with no early stopping, honoring the preference that substantial overfitting is acceptable. Foundation weights stayed frozen; adapters and small task modules were fine-tuned. Saved numeric preprocessing and clinical priors were reused, not refitted on validation.

COMET uses a clinical study baseline, not an invented CT timestamp. A released ever-smoking indicator does not reveal current/former status, which remains missing. TCGA does not release absolute FEV1/FVC volumes in this table; those inputs remain missing, with recorded pre-test ratios and other available clinical fields used. The target-free expanded input hook is shared by training and inference.

Training-selected epoch **99** and validation-reference epoch **12** are saved separately, alongside final weights. At the training-selected checkpoint:

| Measure | Training | Existing validation |
| --- | ---: | ---: |
| FVC equal-patient MAE | 90.90 mL | 184.48 mL |
| COPD AUROC | 1.0000 | 0.8505 |
| COPD cross-entropy | 0.001291 | 1.5259 |
| COPD accuracy at 0.5 | 100.0% | 78.1% |

Actual training fit by cohort is recorded in the audited summary. Every new COMET and TCGA patient is accounted for. COPD training labels were memorized; fibrosis fit approaches the analytic single-slope error floor. These are training-fit results, not evidence of clinical generalization. New source patients were used for fitting, so they are not an independent test set. Prior calibration and test outcomes were not read, and old uncertainty intervals are not attached to the new weights.

Artifacts:

- Data manifest
- Full training receipt
- Train/validation curves
- [Configuration](../configs/lung_expanded_fit.json)
- Fit-selected checkpoint: `checkpoints/lung_expanded_fit/best_training`
- Validation reference: `checkpoints/lung_expanded_fit/best_validation`
- Final checkpoint: `checkpoints/lung_expanded_fit/last`
- Actual COMET GPU demonstration
- Actual TCGA GPU demonstration

Use the expanded input helper for new cohort cases; the earlier strict helper expects complete NHANES volumes and precise OSIC smoking categories:

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python scripts/predict_lung_expanded.py \
  --record-json results/lung_expanded_fit/demos/tcga_input.json \
  --output /tmp/tcga_expanded_prediction.json --device cuda:0
```
