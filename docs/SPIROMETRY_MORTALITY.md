# Do raw spirometry waveforms predict death beyond the standard indices?

Run 2026-11-19. This is the project's first test with a hard outcome and thousands of events. It asks whether a model reading the raw expiratory waveform knows more about a person's survival than the numbers a clinician already reads from the same maneuver.

**Result: the raw waveform added almost nothing.** Standard spirometry indices improved 12-year mortality discrimination over demographics by 0.0096 in the external cohort. Every waveform model added between 0.0001 and 0.0014 on top of that. The internal estimates were all 0.0005 or smaller.

## Cohorts

| Role | Survey | Adults 20–79 | Deaths | Median follow-up |
|---|---|---:|---:|---:|
| Development | NHANES III, 1988–1994 | 14,296 | 5,332 (1,952 within 12 years) | 26.6 years |
| External test | NHANES 2007–2008 | 4,220 | 474 | 11.8 years |
| External test | NHANES 2009–2010 | 4,775 | 356 | 9.9 years |
| External test | NHANES 2011–2012 | 4,295 | 258 | 7.9 years |

Everyone had at least one accepted baseline maneuver in the waveform bank, complete released FEV1, FVC, PEF and FEF25–75, height, BMI, race and ethnicity, and a public-use linked mortality record through 31 December 2019. Participant flow and cause counts · [Cohort builder](../scripts/prepare_spiro_mortality.py)

## Models

All models are ridge Cox regressions fitted on NHANES III with follow-up censored at 12 years. The penalty for each feature set was chosen by five-fold cross-validation inside NHANES III.

- **Demographic:** age, sex, height, BMI, race and ethnicity, smoking status, with age-squared, BMI-squared and two age interactions.
- **Conventional:** demographic plus log FEV1, log FVC, FEV1/FVC, PEF, FEF25–75, FEV1 per height squared, and curvature and age-interaction terms.
- **Shape:** 18 engineered waveform descriptors (timing, concavity, late emptying, between-maneuver spread).
- **Encoder:** 32 principal components of the pretrained 192-dimensional waveform embedding. A randomly initialized encoder is the control.
- **Supervised residual:** a network reads up to eight raw maneuvers per person and learns only a correction to the fitted conventional score. Three arms (pretrained and fine-tuned, pretrained and frozen, trained from scratch), three seeds, five folds each.

## All-cause mortality

Concordance within 12 years. Differences are against the conventional model, with 95% intervals from 1,000 participant bootstraps stratified by survey cycle.

| Model | External C | External difference | NHANES III cross-fitted difference |
|---|---:|---:|---:|
| Demographic | 0.8126 | −0.0096 (−0.0127 to −0.0066) | −0.0067 (−0.0090 to −0.0048) |
| Conventional | 0.8222 | reference | reference |
| + shape descriptors | 0.8228 | +0.0006 (−0.0009 to +0.0021) | +0.0011 (+0.0001 to +0.0021) |
| + random encoder | 0.8228 | +0.0006 (−0.0009 to +0.0021) | +0.0002 (−0.0009 to +0.0013) |
| + pretrained encoder | 0.8235 | +0.0014 (−0.0001 to +0.0030) | −0.0000 (−0.0011 to +0.0010) |
| + frozen-encoder residual | — | +0.0013 (+0.0004 to +0.0021) | +0.0003 (−0.0003 to +0.0009) |
| + fine-tuned residual | — | +0.0010 (+0.0002 to +0.0019) | +0.0005 (−0.0002 to +0.0012) |
| + from-scratch residual | — | +0.0001 (+0.0001 to +0.0002) | +0.0000 (−0.0003 to +0.0003) |

Two supervised arms have external intervals that exclude zero. The gain is about a tenth of what the standard indices themselves add, and it did not replicate in the NHANES III cross-fit. Gradient boosting on five-year death gave the same ordering (AUROC 0.798 conventional, 0.796 with the encoder). Adding eight self-reported diagnoses to both sides left the encoder difference at −0.0001. Full results · Supervised arms

Five-year absolute risk from the 1988–1994 baseline hazard was too high for the later cohorts (observed over expected 0.66). Any use of absolute risk needs recalibration.

## Secondary endpoints

| Endpoint | External events | Conventional | + shape | + pretrained encoder |
|---|---:|---:|---:|---:|
| Chronic lower respiratory death (C) | 43 | 0.888 | −0.005 (−0.012 to +0.002) | −0.008 (−0.019 to +0.001) |
| Reported emphysema (AUROC) | 172 | 0.890 | −0.006 (−0.014 to +0.001) | −0.006 (−0.011 to +0.000) |
| Reported chronic bronchitis (AUROC) | 648 | 0.742 | +0.001 (−0.003 to +0.005) | −0.004 (−0.011 to +0.004) |
| Reported asthma (AUROC) | 1,793 | 0.669 | +0.006 (+0.002 to +0.011) | −0.002 (−0.008 to +0.005) |

Respiratory death in NHANES III (241 events, full follow-up, cross-fitted) showed the same pattern: 0.940 conventional, −0.002 with the encoder. The one positive finding is engineered shape descriptors for asthma. Secondary results

## Limits

- The encoder was pretrained without labels on NHANES III and 2007–2008 waveforms. The 2009–2012 cycles were never seen by it.
- The waveform bank holds 128 resampled points per trace from accepted maneuvers. Rejected efforts and the full 100 Hz record were not modeled.
- Intervals resample participants and ignore the survey strata and sampling weights. Estimates describe the examined sample, not the US population.
- Public-use mortality files perturb a small share of records and group causes into ten categories.
- Some fits at the smallest ridge penalty did not converge. They scored poorly in cross-validation and were never selected.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python scripts/prepare_spiro_mortality.py
(cd scripts && ../.venv/bin/python -c "import embed_spiro as e; e.export('nhanes3','cuda:0',False); e.export('nhanes3','cuda:0',True)")
.venv/bin/python scripts/evaluate_spiro_mortality.py --bootstrap 1000 --jobs 96
for arm in pretrained_finetuned pretrained_frozen scratch; do
  .venv/bin/python scripts/train_spiro_mortality.py --arm $arm --device cuda:0
done
.venv/bin/python scripts/evaluate_spiro_secondary.py
```
