# Part 3: anomaly detection and re-forecasting

**Owner:** Majd

Notebook: `notebooks/03_member_anomalies_and_reforecasting.ipynb` (branch `feature/anomalies`, built on `feature/forecasting`).
Inputs: `data/processed/series.csv`, `modeling.py`, `outputs/selected_models.json`.

## What it does
1. Four training-only detectors: robust 28-day-median score (raw and log1p scale), ARIMA residuals (Part 2's annual Fourier-ARIMA), Local Outlier Factor.
2. Checks flags against the documented real events (Diwali 2017, Nov 2017, Nov 2019, Nov 2024) and by season.
3. Lists detector disagreements with neighbouring days.
4. Compares six repair policies (none, statistical, log-statistical, ARIMA-residual, intersection, consensus) on four forecast windows (three historical folds plus the validation block), refitting SARIMA and Prophet each time.
5. Freezes the winning policy, then scores original vs repaired forecasts on the untouched test targets (identical dates, targets verified unchanged).
6. Threshold sensitivity (robust score 3-7, LOF contamination 1-5%).

## Main results (all tables in `outputs/`)
- Most robust-score and ARIMA-residual flags fall between Oct 25 and Jan 31, and the documented pollution windows contain flags. LOF and the log-scale score are less concentrated there. Without labels, flags are neither confirmed errors nor confirmed real events.
- Repair changed development RMSE by only -0.6% to -2.5%, inconsistently across windows.
- On the final test the frozen policy (ARIMA-residual) raised RMSE by 1.2% (SARIMA) and 2.9% (Prophet). Recommendation: do not delete high-PM2.5 days; use the detectors for review only.
- No labels exist, so no precision/recall is claimed.

## Reproduce
```bash
.venv/bin/python scripts/validate_notebooks.py --notebook 03_member_anomalies_and_reforecasting.ipynb
```
Run notebooks 01 and 02 first if the upstream data contract or selected models change. Do not run `scripts/build_notebooks.py` (it overwrites notebooks). Needs `data/processed/series.csv`; the raw CSV is not required for Notebook 03.

## Limitations
One station, one 54-observed-day test block, development windows shared with Part 2's model selection, ~22% imputed training days, untuned thresholds. The test block was seen in earlier starter runs, so no test-based tuning was done.
