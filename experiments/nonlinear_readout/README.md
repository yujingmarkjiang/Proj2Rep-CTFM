# Bounded nonlinear acquisition-readout study

This research experiment tests whether a small constrained nonlinear correction improves the existing acquisition-specific ridge adapter. It uses the same fixed ten-patient support draws and previously studied common evaluation cohort. It trains no new CT backbone and acquires no data. [Protocol](protocol.md) fixes the candidates, patient-level validation and decision rules before fitting.

The queued launcher runs only after the current twelve-seed series finalizer has completed:

```bash
bash experiments/nonlinear_readout/run_all.sh
```

It runs eight independent tasks on free GPUs0–7 (two manufacturers × two body regions × two support draws). Each task selects models using only fivefold grouped validation within its ten support patients. GPU utilization may be modest because the feature-space models are small; no extra work is added to occupy hardware.400 updates is a hard limit per neural fit, with fixed checkpoint choices.

Task CLI, for an individually allocated device after the current series:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/nonlinear_readout/train.py 10 C 0 --device cuda:0
```

Outputs are under `results/nonlinear_readout_v1/`:

- `heads/*.pt` and `heads/*.json`: fitted recipes, support-only per-patient validation losses, normalization and source hashes.
- `logs/task_*.log`: progress for the eight tasks.
- `training_complete.json`: all eight task processes completed.
- `agreement.csv`, `draw_agreement.csv`, `overall.csv`: every group, draw and acquisition condition, paired uncertainty, strong adapter comparator, and full-view refined comparator.
- `selected_recipes.csv`: exactly which model each support-only selector chose.
- `report.md` and `evaluation_complete.json`: prespecified gate results and final provenance. Failed gates retain existing models.
- `failed.json`: a launcher or training/evaluation failure; logs retain the reason. Incomplete task files are never used as completed models.

`READY.json` seals protocol, implementation, dependencies and independent test evidence. Training/evaluation abort if sealed files change. Completed task outputs can be reused only when support, parent and frozen-source hashes match. The evaluator refuses repeated scoring after a completed report. If a failure needs repair, retain the failed evidence and create a separately reviewed protocol/version rather than tuning to common-cohort scores.

This study never modifies RC1, RC2 or any release weights. Even if every numerical gate passes, promotion needs separate review. Repeated use of the internal117-patient cohort is exploratory and does not establish clinical readiness or external validation.
