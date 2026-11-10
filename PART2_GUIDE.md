# Your Part 2: forecasting and evaluation

Start with `notebooks/02_member_forecasting_and_evaluation.ipynb`. It now has executed comparisons, explanations, limitations, and a Part 3 handoff. Read each explanation and reproduce the results before presenting them as your work.

## Branch and upstream dependency

Local branch: `feature/forecasting`. It was created from `origin/dev`, then fast-forwarded to the teammate's `feature/decomposition` commit `33bd6cb`, which includes the data-cleaning branch. Neither remote `dev` nor `main` was modified. Part 2 is published on `feature/forecasting`; integration into `dev` remains a separate reviewed step.

The GitHub connector could not access the private PRs and GitHub CLI is no longer signed in, but Git fetched the branches successfully. The dependency review used those fetched branch files, not GitHub PR comments or approval status. This is not a formal approval of PR #1 or #2.

You can push `feature/forecasting` independently of the Part 1 merges. For a focused Part 2 review, have the team merge PR #1 and then PR #2 into `dev`; until then a PR into `dev` also includes the Part 1 dependency changes. If the teammate revises the dependencies, synchronize and rerun against the revised contract.

The repository-local Git email has been corrected for new commits. GitHub attribution requires that address to be verified on the intended account. No global identity or existing commit authors were changed.

## What changed

- Uses Part 1's monthly-median gap filling independently within each historical training prefix.
- Adds annual Fourier features with a fixed time origin to ARIMA; compares K=3/K=6 and d=0/d=1.
- Adds explicit yearly Prophet models, with weekly seasonality disabled, on raw and log1p scales.
- Keeps weekly and annual naive baselines plus a weekly SARIMA control.
- Selects models on three expanding-window, 60-day forecasts inside training; evaluates the frozen choices on the original validation block.
- Scores inverse-transformed forecasts in µg/m³; exports failures, fold coverage, rankings, forecasts, diagnostics, and illustrative ARIMA intervals.
- Preserves the `forecast(train, dates, spec)` interface and selected family keys used by Part 3.

## Results to understand

| Selected model / reference | Mean historical-fold RMSE | Separate validation MAE | Separate validation RMSE |
|---|---:|---:|---:|
| Annual Fourier–ARIMA, K=6, ARIMA(1,0,0) | 44.15 | 18.52 | 26.90 |
| Yearly Prophet, log1p | 45.49 | 14.02 | 23.62 |
| Annual naive, 365-day lag | 71.56 | 20.96 | 28.31 |
| Weekly naive, 7-day lag | 74.18 | 40.63 | 61.67 |

All errors are in µg/m³. The validation block contains 57 observed targets; missing targets are excluded. The better model differs between historical folds and the separate validation season. Do not claim a universally superior model.

One log-ARIMA candidate failed convergence in one fold and was excluded from selection. The selected ARIMA has residual autocorrelation. Its nominal 80% interval covered 96.5% of observed validation targets, so uncertainty is not well calibrated in that block. About 22% of the full training series is imputed; scores and decomposition depend on this choice.

## Your next steps

1. Read the updated notebook and its results paragraph; explain why annual Fourier terms help before changing parameters.
2. Review the individual fold scores, not just the mean. Explain how winter and summer differ.
3. Ask the Part 1 owner for provider evidence behind the 1985 error-code interpretation. Repeated maxima can be a ceiling or censoring, so the current interpretation remains an assumption.
4. Review residual autocorrelation, log back-transformation, and the limitations of imputed training observations.
5. Prepare your slides: evaluation design, model explanation, comparisons, and limitations. Use `outputs/02_cv_comparison.png`, `02_validation_forecasts.png`, and the CSV tables.
6. Keep further commits on `feature/forecasting`. After dependency review, open a PR into `dev`; merging is a separate team decision. Do not push feature work directly to `dev` or `main`.

## Run only your notebook

From the repository folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/validate_notebooks.py --notebook 02_member_forecasting_and_evaluation.ipynb
```

Six behavioral checks passed: calendar phase continuity, annual baseline indexing, missing-target scoring, date validation, seasonal imputation preservation, and original-scale log-ARIMA forecasts. Notebook 02 executes without errors; a deliberately logged candidate-fit failure is distinct from notebook execution failure.

Do not run `scripts/build_notebooks.py`: it is the old starter generator and overwrites notebooks. The existing full validation script still runs all notebooks by default; `--notebook` limits execution to your section.

## Handoff to Part 3

Share `modeling.py`, `outputs/selected_models.json`, `outputs/02_run_manifest.json`, and your tables/interpretation. Part 3 must rerun its comparisons using the new configurations and upstream cleaning contract. Its current final-test outputs are stale. No new test scoring was done here, and the original validation/test series rows were verified identical between the old `dev` and the teammate's export.

The legacy starter run had already exposed final-test results to this chat and repository. Be transparent about that history and avoid further test-based tuning. Historical folds also inherit the preprocessing policy chosen on the full training period, so they are development evidence rather than an independent estimate of the entire pipeline's generalization.
