# Presentation plan and validation

The current project brief does not specify duration. Allocate roughly one third to each member once the instructor confirms it. This is a slide plan, not a completed or validated slide deck.

| Slide | Owner | Main question | Required evidence |
|---|---|---|---|
| 1 | Rabeeh | What are we forecasting and why? | Station, pollutant, units, decision context; concentration vs AQI |
| 2 | Rabeeh | What did the raw data require us to clean? | Size, missingness/gaps, duplicates, invalid values, coverage threshold |
| 3 | Rabeeh | What time-series structure exists? | ADF caveat, ACF/PACF, classical/STL findings |
| 4 | Amjad | How did we avoid optimistic evaluation? | Chronological split, horizon, naive baseline, validation/test distinction |
| 5 | Amjad | Why these forecasting models? | SARIMA orders; Prophet components and assumptions |
| 6 | Amjad | How well did they forecast? | Validation MAE/RMSE, SARIMA AIC/BIC, residual diagnostics |
| 7 | Majd | What counts as a suspicious observation? | Both detectors, features/thresholds, anomaly plot |
| 8 | Majd | Where do the detectors disagree? | Investigated examples; plausible real events vs faults |
| 9 | Majd | Did cleaning help? | Same-test before/after MAE/RMSE, unchanged target evidence |
| 10 | All | What should we recommend? | Supported recommendation, limitations, next steps, attribution |

## Acceptance checklist

- [ ] Three-member exception and presentation duration confirmed.
- [ ] Dataset claim submitted by the team; names added to notebooks/README.
- [ ] Fresh-kernel run succeeds in order; environment versions recorded.
- [ ] Each slide's numbers match a saved table; units and sample counts are shown.
- [ ] Gaps are distinguished from zero concentrations and anomaly flags.
- [ ] Both classical decomposition and STL are covered.
- [ ] ADF is explained as a unit-root test, not proof that every stationarity condition holds.
- [ ] SARIMA and Prophet both appear, with the naive baseline.
- [ ] Validation chooses models/policies; final test does not.
- [ ] At least two anomaly methods and disagreement cases are explained.
- [ ] No precision/recall claims without ground-truth labels.
- [ ] Genuine pollution peaks are not called errors without evidence.
- [ ] Both forecast families are refitted after anomaly handling; common untouched test targets are used.
- [ ] A lack of improvement is reported honestly.
- [ ] Limitations include station representativeness, imputation, horizon, and one-block validation unless extended.
- [ ] All members have comparable speaking time and can explain another member's main result.
- [ ] Slides exported as requested by instructor; repository includes notebooks and README.

## Rehearsal questions

Rabeeh: Why use daily rather than hourly data? Why 18 hours? Does the weekly period fit the evidence? How much was imputed?

Amjad: What does differencing do? Why do we need a naive baseline? When is AIC/BIC comparison meaningful? Are the residuals still predictable?

Majd: Why these features and thresholds? How do we distinguish bad sensors from true pollution? What happens if cleaning worsens forecasts? Which target values remained untouched?

All: What would change with a different station, pollutant or forecast horizon? What conclusion is strongest, and what evidence is still missing?
