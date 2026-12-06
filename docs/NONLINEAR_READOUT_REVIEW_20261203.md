# Independent pretraining review: nonlinear acquisition readouts

Reviewed the fixed exploratory protocol and fitting/evaluation implementation in `experiments/nonlinear_readout/`. The proposed attempt compares bounded nonlinear residual correction with the published acquisition-specific ridge adapter using the same fixed support patients. Its support-only selection and separate held-out assessment are appropriate for an exploratory improvement attempt on the already studied cohort. It is not independent clinical validation.

## Checks completed before the candidate evaluation

- Six independent tests in `tests/test_nonlinear_readout_review.py` passed. These check patient-grouped fold coverage, equal patient weighting despite repeated slab rows, isolation of inner-training normalization from validation patients, identical short-refit/long-run checkpoint trajectories, portable serialization, the bounded correction, the 400-update limit, the conservative 1% improvement selector, and CPU-versus-CUDA prediction agreement for the same frozen network.
- A real support-only GE chest draw-0 stride-8 fit ran the entire 400-update grouped-CV procedure on CPU. The recomputed published ridge validation losses matched the stored history at the implementation's asserted tolerance. The selector retained the published ridge-10 recipe. No common-cohort evaluation prediction was scored. The audit is `logs/nonlinear_readout_independent_support_smoke.json`.
- All four full-grid refined-baseline archives contain the required patient, physical slab centre, routine-image target and refined prediction keys. Every common-patient target array matches the existing supplied-dose target exactly across both directions and both fitted draws. The cohort identity and physical-slab order were independently checked without scoring outcomes.
- Training uses inner-fit normalization, whole-patient validation splits, fixed candidate widths/update counts, deterministic seeds and support-only recipe selection. Existing published support losses are explicitly cross-checked before accepting a fitted task.

## Implemented safeguards confirmed after review

The implementer added an explicit refined-baseline physical-slab-order assertion; bitwise pre/postserialization prediction checks on three fixed support-feature probes per mode for both selected and nonlinear variants; and protocol wording aligned with the strict greater-than-1% selector. These are implementation checks, not new scientific selection criteria.

The prespecified promotion gates require a positive equal-group sparse-view paired interval versus the strong acquisition-specific adapter, per-group sparse-view noninferiority, and supplied-dose noninferiority against the stronger existing final-block refinement. Both fitted draws reuse common evaluation patients. Report all conditions and failed gates, with intervals conditional on the fitted models. The final-block baseline uses ten support patients from each of two regions; the new head uses ten from one region, so describe comparisons as complete adaptation recipes. The experiment must not automatically alter RC1 or RC2.
