# Air-quality forecasting and anomaly detection (OpenAQ)

Forecasting daily PM2.5 pollution in New Delhi (OpenAQ data, 2016–2025) with SARIMA and Prophet, and testing whether cleaning anomalies from the history improves forecasts.

**Team project** (EPITA MSc AI Systems, time-series course): Rabeeh Abou Ismail, Amjad Bsat, Majd Hammoud.

**My part: anomaly detection.** I built 4 detectors and 6 repair policies for flagged values, then re-ran the forecasts to measure how each policy changed accuracy. The best policy did **not** improve the forecasts (RMSE rose 1.2% for SARIMA and 2.9% for Prophet), which suggests many flagged "anomalies" were real pollution peaks rather than sensor errors.

Original team repository: private.

---

# OpenAQ time-series project — three-person workflow

**Part 3 update:** see [PART3_GUIDE.md](PART3_GUIDE.md) (anomaly detection and re-forecasting, branch `feature/anomalies`).

**Part 2 update:** see [Part 2: forecasting and evaluation](#part-2-forecasting-and-evaluation) for the current annual-seasonal forecasting workflow and executed results on `feature/forecasting`. Notebook 02 now selects models using three historical folds. Part 3 has since been rerun with these configurations; the initial validation report remains historical.

## Start here

This workspace contains a real raw dataset and three executable, guided notebooks. The notebooks provide a first implementation and reproducible outputs; each member must develop the interpretation, investigate sensitivity, and defend the choices. Executed outputs are preliminary results, not a finished scientific conclusion.

**Dataset:** 471,353 OpenAQ measurement rows; 79,929,928 bytes (~80 MB decimal) in `data/raw/openaq_2016_2025_raw.csv`. All 6,267 original daily `.csv.gz` files are preserved in `data/raw/records/`. There are 3,291,688 bytes of original compressed files. The combined CSV preserves all records and adds `source_file`; it is not cleaned or resampled.

- Stations: Del Norte (location 2178, coordinates in raw data: 35.1353, -106.584702) and New Delhi (8118, 28.63576, 77.22445).
- Archive partitions: 2016–2025. Some final records are timestamped **2026-01-01 at local midnight**; partition year is not an exact timestamp filter.
- Del Norte contains multiple pollutants; New Delhi contains PM2.5. Units are pollutant-specific: ppm and µg/m³. Do not mix them or average stations together.
- Main notebook target: daily New Delhi PM2.5, sensor 23534. Del Norte supplies a substantial multivariate extension, robustness study or alternative target. Switching requires updating station, sensor, unit and timezone deliberately.
- Raw audit found **7,630 negative values** across both stations; there are also coverage gaps to quantify. Missing timestamps are not represented by blank rows, so a zero null-cell count does not mean complete data.
- No verified anomaly labels are included. Real pollution extremes are not automatically bad measurements.
- `data/raw/manifest.json` records each source URL, byte count and SHA-256; `download_summary.json` records totals. Downloaded 2026-10-27.

## Requirements and scope

The authoritative working brief is the ZIP's `assignments/2_project.md` (extracted under `course_requirements/`). It specifies a **four-person team**; this plan implements your requested **three-person split**, but you should confirm that exception with the instructor. Claim OpenAQ with your members' names and its link in the relevant Teams post; nothing has been posted on your behalf.

`assignments/1_presentation.md` is a separate **article presentation**, for two people and 10–12 minutes. It is not the project presentation rubric. The original ZIP’s `assignments/old/` contains an older three-detector project and 25-minute defense; those rules are not assumed to supersede the current brief. The current project brief gives no presentation duration. Confirm timing before final rehearsal.

| Requirement in current brief | Owner | Evidence |
|---|---|---|
| Data visualization and missing values | Rabeeh | Raw audit, coverage plot, explicit cleaning contract |
| ADF and ACF/PACF | Rabeeh | Stationarity table, correlation plots, interpretation |
| Classical and STL decomposition | Rabeeh | Both figures; trend/seasonal/residual explanation |
| ARIMA/SARIMA and Prophet | Amjad | Candidate selection, saved configurations, explanations |
| RMSE, MAE and SARIMA AIC/BIC | Amjad | Validation scores, residual diagnostics, naive baseline |
| At least two anomaly methods | Majd | Robust residual score and Local Outlier Factor |
| Anomaly visualization and impact | Majd | Flags, disagreements, investigated event examples |
| Refit both forecasting models after cleaning | Majd, with Amjad review | Original/cleaned test comparison on identical targets |
| Slides, GitHub code and README | All three | Reproducible notebooks, this README, presentation checklist |

## Balanced ownership

| Member | Independent work and depth | Deliverable | Peer review |
|---|---|---|---|
| Rabeeh — Data and time-series structure | Provenance, units/timezones, missingness, duplicate policy, stationarity, seasonality and both decompositions | Notebook 01, `series.csv`, `contract.json`, three evidence-backed findings | Reviews anomaly interpretation and plausible real events |
| Amjad — Forecasting and experimental design | Model rationale, seasonal naive, SARIMA/Prophet selection, rolling validation extension, residuals and uncertainty | Notebook 02, selection JSON, validation tables and figures | Reviews data contract and split boundaries |
| Majd — Anomalies and impact | Statistical/ML detectors, disagreement cases, conservative cleaning, fixed-test reforecasting and conclusions | Notebook 03, flags, impact tables and figures | Reviews metrics, selection discipline and forecast comparison |

Each owner writes their own explanations, investigates at least one sensitivity question, and presents their own evidence. Shared code in `modeling.py` keeps evaluation identical and reduces Majd's duplicated forecasting work. No member is assigned only formatting or slides.

## Suggested workflow (five work sessions)

1. **Align together:** confirm team exception and dataset claim, assign names, agree the target/pollutant, explain raw schema, read the current brief. Set Git branches `member1-data`, `member2-forecasting`, `member3-anomalies` if your team uses branches.
2. **Freeze the contract:** Rabeeh audits and exports the series/splits. In parallel Amjad prepares model rationale and evaluation design; Majd prepares detector rationale and event-review criteria. Review the data contract together before tuning.
3. **Develop analyses:** Rabeeh strengthens coverage/decomposition interpretation. Amjad runs forecasting and adds rolling validation. Majd studies training anomalies using only the training prefix. Freeze model and cleaning choices using validation.
4. **Integrate once:** Majd reruns both model families on original and cleaned history; all members review identical test targets, observed-day counts and model convergence. If a genuine implementation bug changes the experiment, document it; do not iteratively optimize against test outcomes.
5. **Reproduce and rehearse:** restart kernels, run 01 → 02 → 03, review all claims against saved outputs, make slides, and rehearse equal speaking shares. Every member should answer one question about another member's methods.

Dependencies are sequential for the final run, but conceptual work and training-only investigation can happen in parallel.

## Run locally

Use a modern Python (the validation environment uses Python 3.12). The original course Poetry file pins an older Python and is preserved separately; this folder has its own environment.

From `team_project` in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_openaq.py
.\.venv\Scripts\python.exe -m jupyter notebook
```

The data is already downloaded; the downloader is for reproducing or resuming it. It needs internet access but no OpenAQ key or AWS credentials. Open notebooks in numbered order using the environment above. Running from this folder or `notebooks/` works. To execute all notebooks and save their outputs automatically:

```powershell
.\.venv\Scripts\python.exe scripts/validate_notebooks.py
```

The notebooks have ordinary Python 3 metadata. The validation script creates a project-local kernel pointing to its own Python. No globally registered kernel is required.

### Data handoffs

- Notebook 01 → `data/processed/series.csv`: `ds`, daily raw mean, observed-hour count, coverage-qualified `y`, and frozen split. `contract.json` records selection and cleaning rules.
- Notebook 02 → `outputs/selected_models.json`, validation scores and figures.
- Notebook 03 → cleaning-selection scores, anomaly flags, final forecasts and scores.
- `outputs/*.png` are presentation-ready evidence; the team must add captions and interpretation.

### Evaluation rules

Use chronological train → 60-day validation → 60-day test. Daily means require 18 observed hourly bins. Only training values are imputed; missing evaluation targets are excluded. Training-only repair may interpolate within the historical prefix, but it never draws from the forecast horizon. Detect anomalies again on train+validation only after freezing policy. Both models use the same test dates, units and horizons. AIC/BIC are not comparable across Prophet and SARIMA or across different cleaned responses. The first run uses one validation block: strengthen claims with expanding-window validation before the final presentation.


## Part 2: forecasting and evaluation

Notebook `notebooks/02_member_forecasting_and_evaluation.ipynb` compares annual Fourier–ARIMA, yearly Prophet on raw/log scales, and weekly/annual baselines. The shared `forecast(train, dates, spec)` interface keeps Part 3 compatible with annual Fourier phases and inverse transforms.

The original selection uses three expanding-history, 60-day forecasts starting 2024-01-01, 2024-07-01, and 2025-01-01. Imputation is recomputed inside each history; missing evaluation targets are excluded. The **top four candidates are practically tied (mean RMSE 44.15–45.67 µg/m³)**, with a 1.52-point spread much smaller than fold variability. This is not a formal equivalence test or evidence of one clear winner.

| Frozen model / reference | Original mean fold RMSE | Separate validation MAE | Separate validation RMSE |
|---|---:|---:|---:|
| Annual Fourier–ARIMA, K=6, ARIMA(1,0,0) | 44.15 | 18.52 | 26.90 |
| Yearly Prophet, log1p | 45.49 | 14.02 | 23.62 |
| Annual naive, 365-day lag | 71.56 | 20.96 | 28.31 |
| Weekly naive, 7-day lag | 74.18 | 40.63 | 61.67 |

Errors are in µg/m³; the separate validation block has 57 observed targets. A log-ARIMA candidate failed convergence in one original fold and was excluded. Selected ARIMA residuals remain autocorrelated, and its nominal 80% interval covers 96.5% of the observed validation targets. About 22% of training days are imputed. The inherited 1985-value interpretation needs provider evidence; log inverse forecasts are median-style, not bias-corrected means.

**Smog-season robustness:** the original selection folds omit November–December. Two additional 60-day folds starting 2023-11-01 and 2024-11-01 compare raw/log Prophet and the frozen ARIMA/annual baseline. These are explicitly post-review, post-test-exposure robustness checks, not additional selection folds. Log-Prophet has higher RMSE than raw Prophet in both smog-season windows: 76.26 vs 63.67 in 2023 and 100.96 vs 97.23 in 2024 (59 observed days each). Its small original average advantage therefore does not generalize to winter RMSE; in 2024 its MAE is nevertheless lower. See `outputs/02_smog_robustness_scores.csv`, the associated forecasts/manifest, and `02_smog_robustness.png` for reproducible results. The selected models remain unchanged, and no new test scoring is performed.

Run only Part 2 from the repository folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/validate_notebooks.py --notebook 02_member_forecasting_and_evaluation.ipynb
```

Part 3 consumes `modeling.py`, `outputs/selected_models.json`, and the unchanged Part 1 series/contract. Use the current output manifests to distinguish original selection, separate validation, and post-review robustness. Avoid using the existing legacy final-test tables as updated Part 2 results. The legacy test has already been exposed; do not retune against it. Historical folds also inherit a preprocessing policy chosen on the full training period, so they are development evidence rather than an independent test of the entire pipeline.

Keep work on `feature/forecasting` and review it through a PR into `dev`; do not push directly to `dev` or `main`. The branch includes Part 1 commit `33bd6cb`, so its PR diff includes those dependencies until they are merged into `dev`. Do not run `scripts/build_notebooks.py`: it overwrites current notebooks with the old starter templates.

## Sources and attribution

- [OpenAQ public archive documentation](https://docs.openaq.org/aws/about)
- [OpenAQ download guide](https://docs.openaq.org/aws/year-guide)
- [OpenAQ on the AWS Open Data Registry](https://registry.opendata.aws/openaq/)

Cite OpenAQ and the underlying measurement providers in your submission. The registry notes that licensing varies by provider; the raw CSV does not include complete provider/license metadata. Resolve the specific provider attribution before publishing the dataset itself. Raw data is excluded by `.gitignore`; commit notebooks, code, methodology and reproducible download instructions to your GitHub repository.
