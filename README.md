# OpenAQ time-series project — three-person workflow

**Part 3 update:** see [PART3_GUIDE.md](PART3_GUIDE.md) (anomaly detection and re-forecasting, branch `feature/anomalies`).

**Part 2 update:** see [PART2_GUIDE.md](PART2_GUIDE.md) for the current annual-seasonal forecasting workflow and executed results on `feature/forecasting`. Notebook 02 now selects models using three historical folds. The original Part 3 final-test outputs and the initial validation report remain historical until Part 3 is rerun with these configurations.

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
| Data visualization and missing values | Member 1 | Raw audit, coverage plot, explicit cleaning contract |
| ADF and ACF/PACF | Member 1 | Stationarity table, correlation plots, interpretation |
| Classical and STL decomposition | Member 1 | Both figures; trend/seasonal/residual explanation |
| ARIMA/SARIMA and Prophet | Member 2 | Candidate selection, saved configurations, explanations |
| RMSE, MAE and SARIMA AIC/BIC | Member 2 | Validation scores, residual diagnostics, naive baseline |
| At least two anomaly methods | Member 3 | Robust residual score and Local Outlier Factor |
| Anomaly visualization and impact | Member 3 | Flags, disagreements, investigated event examples |
| Refit both forecasting models after cleaning | Member 3, with Member 2 review | Original/cleaned test comparison on identical targets |
| Slides, GitHub code and README | All three | Reproducible notebooks, this README, presentation checklist |

## Balanced ownership

| Member | Independent work and depth | Deliverable | Peer review |
|---|---|---|---|
| 1 — Data and time-series structure | Provenance, units/timezones, missingness, duplicate policy, stationarity, seasonality and both decompositions | Notebook 01, `series.csv`, `contract.json`, three evidence-backed findings | Reviews anomaly interpretation and plausible real events |
| 2 — Forecasting and experimental design | Model rationale, seasonal naive, SARIMA/Prophet selection, rolling validation extension, residuals and uncertainty | Notebook 02, selection JSON, validation tables and figures | Reviews data contract and split boundaries |
| 3 — Anomalies and impact | Statistical/ML detectors, disagreement cases, conservative cleaning, fixed-test reforecasting and conclusions | Notebook 03, flags, impact tables and figures | Reviews metrics, selection discipline and forecast comparison |

Each owner writes their own explanations, investigates at least one sensitivity question, and presents their own evidence. Shared code in `modeling.py` keeps evaluation identical and reduces Member 3's duplicated forecasting work. No member is assigned only formatting or slides.

## Suggested workflow (five work sessions)

1. **Align together:** confirm team exception and dataset claim, assign names, agree the target/pollutant, explain raw schema, read the current brief. Set Git branches `member1-data`, `member2-forecasting`, `member3-anomalies` if your team uses branches.
2. **Freeze the contract:** Member 1 audits and exports the series/splits. In parallel Member 2 prepares model rationale and evaluation design; Member 3 prepares detector rationale and event-review criteria. Review the data contract together before tuning.
3. **Develop analyses:** Member 1 strengthens coverage/decomposition interpretation. Member 2 runs forecasting and adds rolling validation. Member 3 studies training anomalies using only the training prefix. Freeze model and cleaning choices using validation.
4. **Integrate once:** Member 3 reruns both model families on original and cleaned history; all members review identical test targets, observed-day counts and model convergence. If a genuine implementation bug changes the experiment, document it; do not iteratively optimize against test outcomes.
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

## Sources and attribution

- [OpenAQ public archive documentation](https://docs.openaq.org/aws/about)
- [OpenAQ download guide](https://docs.openaq.org/aws/year-guide)
- [OpenAQ on the AWS Open Data Registry](https://registry.opendata.aws/openaq/)

Cite OpenAQ and the underlying measurement providers in your submission. The registry notes that licensing varies by provider; the raw CSV does not include complete provider/license metadata. Resolve the specific provider attribution before publishing the dataset itself. Raw data is excluded by `.gitignore`; commit notebooks, code, methodology and reproducible download instructions to your GitHub repository.
