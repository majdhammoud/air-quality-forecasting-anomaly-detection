# Execution validation — 2026-10-27

All three notebooks ran sequentially against the downloaded OpenAQ dataset in the project-local Python 3.12 environment. All 17 code cells executed; notebook schema validation passed and no error outputs remain. Exact core dependency versions are in `requirements-validated.txt`.

Verified artifacts include data audit, daily series, split/cleaning contract, decomposition and diagnostic figures, validation scores, selected model and cleaning configurations, anomaly flags, final forecasts, and test scores.

## Preliminary findings and limits

- Raw archive: 471,353 measurements, 6,267 original files, 79,929,928-byte combined CSV.
- Main modeling target: New Delhi PM2.5, daily local time, at least 18 distinct observed hours per day.
- Training: 3,219 days, of which 2,538 meet coverage. **681 days (21.2%) are filled by the declared training-imputation policy.** Investigate long missing blocks and imputation sensitivity before making strong claims.
- Validation: 60 days, 57 observed targets. Test: 60 days, 54 observed targets. Missing evaluation targets are excluded, not filled.
- Validation selected the intersection cleaning policy. Models were refitted and compared on identical untouched test observations.
- Preliminary test RMSE: seasonal naive 99.93; Prophet original 76.08 and cleaned 74.82; SARIMA original 129.08 and cleaned 112.22, in µg/m³. These are exploratory, single-origin results. SARIMA remained worse than the baseline despite improving after repair.
- No independently verified anomaly labels or provider-level event investigations were added. Cleaning improvements do not establish that flagged observations were sensor errors.
- Stronger model claims require the planned expanding-window evaluation, missing-data sensitivity checks, and event interpretation. Full scientific/presentation validation remains the team's responsibility.

The first sandboxed Jupyter launch stalled during startup and was stopped; the successful verification used a local Jupyter kernel outside that restriction. No data or results were fabricated to bypass execution.
