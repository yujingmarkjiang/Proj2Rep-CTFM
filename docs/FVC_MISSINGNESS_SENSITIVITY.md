# Paired FVC accuracy with missing outcomes

The new research module [fvc_missingness_v2.py](../src/lungct/fvc_missingness_v2.py)
adds algebraic sensitivity analysis to the frozen v1 outcome-selection rules.
It does not change any trained model, prediction, target window or v1 artifact.
Implementation tests use synthetic examples only; no external or held-out
patient outcomes have been opened for this extension.

## Population and denominators

Each successful paired forecast must have exactly one outcome/status row.
The analysis reports the whole paired-forecast denominator and separately counts:

- confirmed alive with native lungs at the nominal target, with observed
  in-window FVC;
- confirmed alive with native lungs, without in-window FVC;
- death before the nominal target;
- transplantation before the nominal target;
- unknown target vital or lung status without a confirmed terminal event.

The last three groups remain visible in the mutually exclusive flow. These
terminal counts are flow categories, not death/transplant event-incidence
counts: a transplanted patient who also died before target enters the death
category. They are outside the
confirmed-alive/native-lung accuracy estimand, and receive no artificial FVC or
paired-error contribution. As in v1, confirmed death takes precedence when both
terminal-event categories apply. A measurement does not override an explicitly
unknown target status. Source eligibility and prediction failures require a
separate flow denominator; this module starts with successful paired forecasts.

The complete-case estimate describes patients with selected FVC. The expanded
finite-panel estimand includes **all confirmed alive/native paired forecasts**,
treating missing in-window FVC outcomes as unknown. The two denominators differ.
Neither estimate establishes accuracy among patients who died, underwent
transplantation, or have unknown target status.

## A bound that does not need an imputed FVC

For fixed CT-enabled prediction `a_i`, reference prediction `b_i` and an outcome
`y_i`, define the paired absolute-error difference

`d_i = |a_i − y_i| − |b_i − y_i|`.

Applying the triangle inequality in both directions gives

`−|a_i − b_i| ≤ d_i ≤ |a_i − b_i|`.

This is an algebraic derivation, independent of a missingness model. The bounds
are sharp when the missing mathematical outcome can be any real number:
outcomes on opposite sides of both predictions attain the two endpoints.
Intermediate paired differences are attainable between the predictions. No
positivity or physiological range is imposed on the missing outcome. These
universal bounds remain valid for positive FVC, but can be wider than the
positive-support bounds if model predictions are negative.

Let `O` be the sum of the observed patient paired differences, `C_M` the sum of
`|a_i − b_i|` over missing-FVC alive/native patients, and `N_A` the total
confirmed-alive/native denominator. Then

`(O − C_M)/N_A ≤ full-panel mean paired difference ≤ (O + C_M)/N_A`.

Missing patients can attain their respective endpoints simultaneously, so this
is the sharp finite-panel interval over unrestricted real missing outcomes.
With no missing outcomes it reduces to the observed mean. When both predictions
are identical for a missing patient, that patient's paired difference is exactly
zero even though their individual absolute errors remain unknown. If nobody is
confirmed alive/native, the interval and complete-case estimate are `null`.

These are **identification bounds, not confidence intervals**. They do not add
sampling uncertainty, address selection into the source cohort, or establish
transport to other patients or hospitals. A bound crossing zero is not a
probability statement; a bound excluding zero is not a significance test or
clinical-utility claim.

## Prediction-separation ceiling

The reverse triangle inequality also implies

`|mean paired difference| ≤ mean |CT prediction − reference prediction|`.

The module reports that deterministic ceiling for the confirmed alive/native
panel and the observed complete cases. It also reports the prediction-only
ceiling across all paired forecasts, which can be computed before outcomes.
The latter is an algebraic diagnostic and does not define an FVC endpoint after
a terminal event. Almost identical predictions cannot produce an arbitrarily
large average improvement in paired MAE in that same panel, whatever the
unobserved outcomes are. This ceiling does not establish that any improvement
occurs or that its size matters clinically.

## Prespecified signed-fraction scenarios

The source-defined grid is `t = −1, −0.75, −0.5, −0.25, 0, 0.25, 0.5, 0.75, 1`.
Each scenario assumes the missing patient's paired difference is

`d_i(missing) = t × |a_i − b_i|`.

The corresponding full-panel mean is `(O + t × C_M)/N_A`. These assumptions
span both universal endpoints. They posit error differences, without generating
FVC values or estimating a missingness mechanism. Negative fractions favor the
primary model in missing patients; positive fractions favor the reference.
Zero assumes equal paired errors in missing patients. It is **not** a
missing-at-random assumption and does not assume that missing patients resemble
observed patients.

When `C_M > 0`, the exact algebraic zero-crossing fraction is `t* = −O/C_M`.
If it lies outside `[-1,1]`, no permitted missing-difference assignment can change
the full-panel sign to zero. If it lies inside, the output reports the crossing
even when it falls between grid points. With no observed FVC this remains an
algebraic crossing, not a reversal of observed evidence. No clinically useful
margin, equivalence margin or statistical significance threshold is supplied.
Grid overrides must be finalized before outcome access and remain ordered,
unique and bounded by `−1` and `1`, including zero.

For example, consider three synthetic alive/native patients. The observed
patient's difference is `−20 mL`; two missing patients' prediction separations
are `50 mL` and `20 mL`. Complete-case performance is `−20 mL`, while the
full-panel interval is `[-30, 16.67] mL`, with a zero crossing at `t = 2/7`.
The zero-fraction assumption gives `−6.67 mL`, because each patient retains
equal weight in the three-person denominator. Adding a death, transplant or
unknown-status patient does not expand these alive/native bounds.

## Reporting and interpretation

Report the denominators, missingness-reason counts, complete-case estimate,
full-panel bounds, separation ceilings, fraction assumptions and results
together. The [TARMOS framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC8168830/)
supports planning missing-data methods in advance, reporting missingness and
interpreting all analyses in light of their assumptions. The
[external-validation tutorial](https://www.bmj.com/content/384/bmj-2023-074820)
also treats missing-data handling as an explicit evaluation issue. Neither
source prescribes this project-specific algebraic analysis; its bound follows
from the derivation above.

This extension does not replace follow-up efforts, a clinically specified
estimand, informative-missingness review, calibration assessment or sampling
uncertainty. It does not assert that missingness is ignorable or repair unknown
survival status. The final protocol must define how these sensitivity results
complement its primary accuracy analysis before confirmatory evaluation.

```python
from lungct.fvc_missingness_v2 import paired_missingness_sensitivity

result = paired_missingness_sensitivity(predictions, outcomes, protocol)
```

The input format matches the frozen v1 paired evaluator. Outcomes are selected
with its unchanged nearest-in-window rule and temporal/event guards. Duplicate
or incomplete patient panels, contradictory known event status, changed nominal
horizons and invalid numeric predictions are rejected. The result is
deterministic and contains no imputed FVC. Run its synthetic checks with:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_fvc_missingness_v2.py
```

The 26 tests independently enumerate outcome grids to check bound coverage and
attainability, enumerate asymmetric missing panels, preserve all patient/status
denominators, and cover zero separation, all/no observed outcomes, tipping,
unchanged inputs, numeric guards and JSON-safe output.
