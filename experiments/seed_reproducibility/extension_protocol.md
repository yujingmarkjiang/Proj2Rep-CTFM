# Consecutive-seed extension after relocation

Specified 3 December 2026 as a retrospective extension of the existing seven-seed analysis. Include every consecutive seed starting at 1, without selecting models by score. The first snapshot uses all completed seeds 1–10; a second uses all seeds 1–12 once both routes finish every fold. Preserve the fixed seven-seed outputs and manuscript claims.

Reuse the supplied-dose condition, cohort, patient-bootstrap method, random seed, fold/target validation and first-seed reconciliation in `protocol.md` and `evaluate.py`. Write separate output directories and an explicit analysis manifest. This extension adds training repetitions on the same 197 patients; it does not add patients or independent validation. Full-view supplied-dose predictions and independently reconstructed dose/view stress tests remain separate analyses.

Run from the project root:

```bash
.venv/bin/python experiments/seed_reproducibility/extended.py --seeds 1:10 --output results/seed_reproducibility_10seed_v1
.venv/bin/python experiments/seed_reproducibility/extended.py --seeds 1:12 --output results/seed_reproducibility_extended_v1
```

Validation: replaying seeds 1–7 in a separate directory reproduced all four original CSV tables exactly. The extension preflights every required fold archive and training record before writing results. The fixed seven-seed output directory cannot be selected as its destination.
