from pathlib import Path
import nbformat as nbf
import textwrap

ROOT = Path(__file__).resolve().parents[1]

def md(s): return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s): return nbf.v4.new_code_cell(textwrap.dedent(s).strip())
def save(name, cells):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    nbf.validate(nb)
    nbf.write(nb, ROOT / 'notebooks' / name)

setup = code('''
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'scripts' / 'download_openaq.py').exists())
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'figure.figsize': (12, 4), 'axes.grid': True})
SEED = 42
''')

save('01_member_data_and_decomposition.ipynb', [
md('''
# Member 1 — Data quality, time-series structure, and decomposition
**Owner:** replace with name. **Reviewer:** Member 3.

Question: What constitutes a defensible, regular air-quality time series, and what structure can we forecast?
Own the data dictionary, missingness/duplicate audit, station selection, ADF, ACF/PACF,
classical decomposition and STL. Deliver `series.csv`, `contract.json`, figures, and three slide-ready findings.

Raw OpenAQ measurements remain untouched. Files cover two independent stations; never pool their readings.
The main default is New Delhi PM2.5, with Del Norte available for extension. These are concentrations,
not an Air Quality Index. High pollution can be a real event, not a sensor fault.
Run the downloader from the README first. No synthetic data or anomaly labels are supplied.
'''), setup,
code('''
raw_path = ROOT / 'data/raw/openaq_2016_2025_raw.csv'
assert raw_path.exists(), 'Run python scripts/download_openaq.py first.'
raw = pd.read_csv(raw_path)
display(raw.head(), raw.shape, raw.dtypes)
display(raw.groupby(['location_id', 'location', 'parameter', 'units'], dropna=False).size().rename('rows').to_frame())
'''),
md('''
## Audit before cleaning
Measure missing cells, unparseable timestamps, nonnumeric/negative concentrations and duplicate observation keys.
UTC parsing preserves instants across changing offsets. Retain local time for calendar interpretation.
Duplicates may represent repeated ingestion or conflicting values; inspect them before choosing an aggregation rule.
'''),
code('''
raw['timestamp'] = pd.to_datetime(raw['datetime'], utc=True, errors='coerce')
raw['numeric_value'] = pd.to_numeric(raw['value'], errors='coerce')
key = ['location_id', 'sensors_id', 'parameter', 'units', 'timestamp']
audit = pd.Series({'rows': len(raw), 'bad_timestamps': raw.timestamp.isna().sum(),
    'nonnumeric_values': raw.numeric_value.isna().sum(), 'negative_values': raw.numeric_value.lt(0).sum(),
    'duplicate_keys': raw.duplicated(key).sum(), 'exact_duplicate_rows_without_source': raw.drop(columns='source_file').duplicated().sum()})
display(audit, raw.isna().sum())
display(raw.loc[raw.duplicated(key, keep=False)].head(20))
audit.to_csv(OUT / 'data_quality_audit.csv', header=['count'])
'''),
md('''
## Freeze the target and preprocessing contract
Default: station 8118, PM2.5, one sensor and one unit; daily mean in Asia/Kolkata.
Require at least 18 distinct observed hours per day (75% coverage). Negative values become missing;
valid zeros remain. Deduplicate exact timestamp keys by mean as a documented provisional policy.
Do not silently convert units or concatenate sensor replacements.

The last 60 days are validation and the following 60 days test. The test remains untouched for evaluation.
Only training gaps are forward-filled (at most 3 days), then filled with the training median.
This fallback is explicit and needs sensitivity analysis if missingness is substantial.
The training EDA below does not use future values to choose the model.
'''),
code('''
LOCATION_ID, PARAMETER = 8118, 'pm25'
TIMEZONE, MIN_HOURS, SEASON = 'Asia/Kolkata', 18, 7
subset = raw.loc[(raw.location_id == LOCATION_ID) & (raw.parameter == PARAMETER)].copy()
display(subset.groupby(['sensors_id', 'units']).size().rename('rows').to_frame())
assert subset.sensors_id.nunique() == 1 and subset.units.nunique() == 1, 'Choose one sensor/unit explicitly.'
subset = subset.dropna(subset=['timestamp'])
subset.loc[subset.numeric_value < 0, 'numeric_value'] = np.nan
obs = subset.groupby('timestamp').numeric_value.mean().sort_index()
obs.index = obs.index.tz_convert(TIMEZONE)
hourly = obs.resample('h').mean()
daily = hourly.resample('D').agg(['mean', 'count'])
daily.index = daily.index.tz_localize(None)
daily['y'] = daily['mean'].where(daily['count'] >= MIN_HOURS)
daily = daily.loc[daily.y.first_valid_index():daily.y.last_valid_index()].copy()
assert len(daily) > 730, 'Need at least two years for this workflow.'
daily['split'] = 'train'
daily.iloc[-120:-60, daily.columns.get_loc('split')] = 'validation'
daily.iloc[-60:, daily.columns.get_loc('split')] = 'test'
train_raw = daily.loc[daily.split == 'train', 'y']
train = train_raw.ffill(limit=3).fillna(train_raw.median()).asfreq('D')
daily.index.name = 'ds'
daily.to_csv(ROOT / 'data/processed/series.csv')
contract = dict(location_id=LOCATION_ID, parameter=PARAMETER, units=str(subset.units.iloc[0]),
    sensor_id=int(subset.sensors_id.iloc[0]), timezone=TIMEZONE, frequency='D', season=SEASON,
    min_hours=MIN_HOURS, train_end=str(train.index[-1].date()),
    validation_start=str(daily.index[-120].date()), test_start=str(daily.index[-60].date()),
    cleaning='negative to missing; timestamp mean; daily >=18 observed hours; training ffill(3) then median')
(ROOT / 'data/processed/contract.json').write_text(json.dumps(contract, indent=2), encoding='utf8')
display(daily.groupby('split').agg(days=('y','size'), observed_days=('y','count')))
display(pd.Series(contract))
'''),
code('''
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
train_raw.plot(ax=axes[0], title='Training PM2.5 — gaps preserved')
axes[0].set_ylabel(contract['units'])
daily.loc[daily.split == 'train', 'count'].plot(ax=axes[1], title='Observed hourly bins per training day')
axes[1].axhline(MIN_HOURS, color='red', linestyle='--')
plt.tight_layout(); plt.savefig(OUT / '01_data_coverage.png', dpi=160); plt.show()
'''),
code('''
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
tests = []
for label, s in [('level', train), ('first_difference', train.diff().dropna()), ('weekly_difference', train.diff(7).dropna())]:
    result = adfuller(s, autolag='AIC')
    tests.append({'series': label, 'ADF': result[0], 'p_value': result[1], 'lags': result[2], 'n': result[3]})
display(pd.DataFrame(tests))
pd.DataFrame(tests).to_csv(OUT / 'stationarity.csv', index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(train, lags=40, ax=axes[0]); plot_pacf(train, lags=40, ax=axes[1], method='ywm')
plt.tight_layout(); plt.savefig(OUT / '01_acf_pacf.png', dpi=160); plt.show()
'''),
code('''
from statsmodels.tsa.seasonal import seasonal_decompose, STL
classical = seasonal_decompose(train, model='additive', period=SEASON)
classical.plot(); plt.tight_layout(); plt.savefig(OUT / '01_classical_decomposition.png', dpi=160); plt.show()
stl = STL(train, period=SEASON, robust=True).fit()
stl.plot(); plt.tight_layout(); plt.savefig(OUT / '01_stl_decomposition.png', dpi=160); plt.show()
'''),
md('''
## Member work and presentation validation
- Explain the station, sensor, units, local-day definition and time range. Identify missing blocks.
- Compare coverage thresholds 12/18/24 using training only; freeze one policy before the test is opened.
- Explain the ADF null hypothesis; rejecting a unit root does not prove all forms of stationarity.
- Interpret trend, weekly seasonality and residuals. Compare period 7 with annual seasonality where justified.
- Discuss imputation effects and the limits of a two-sided decomposition (descriptive, not an online detector).
- Write **three findings with numbers and figure references**, plus one limitation; do not invent conclusions.

**Handoff to Member 2:** series + contract + proposed differencing/seasonality.
**Review Member 3:** verify that genuine pollution episodes were not casually deleted.
**Slides owned:** dataset/use case; cleaning and coverage; stationarity/decomposition.
**Ready when:** another member can restart and run this notebook and explain every retained/excluded observation rule.
''')])

save('02_member_forecasting_and_evaluation.ipynb', [
md('''
# Member 2 — Forecasting, model selection, and evaluation
**Owner:** replace with name. **Reviewer:** Member 1.

Question: Can SARIMA or Prophet beat a seasonal-naive baseline for future daily PM2.5?
Own model rationale, validation, MAE/RMSE, SARIMA AIC/BIC, residual diagnostics, and forecast plots.
Run Notebook 1 first. This notebook selects configurations on validation only; Notebook 3 performs
the final common test comparison. Do not tune after seeing test results.
'''), setup,
code('''
from modeling import fill_training, metrics, forecast
daily = pd.read_csv(ROOT / 'data/processed/series.csv', parse_dates=['ds']).set_index('ds').asfreq('D')
contract = json.loads((ROOT / 'data/processed/contract.json').read_text())
train = fill_training(daily.loc[daily.split == 'train', 'y'])
valid = daily.loc[daily.split == 'validation', 'y']
assert valid.notna().sum() >= 20, 'Insufficient observed validation days.'
display(pd.Series(contract))
'''),
md('''
## Predeclared candidate set
Compare two small SARIMA configurations and two Prophet trend-flexibility settings.
Weekly seasonality is a starting hypothesis, not a finding. Prophet also models yearly seasonality.
Select each family by validation RMSE; use MAE to describe sensitivity to large errors.
AIC/BIC apply to fitted SARIMA models on the same training response, not to Prophet or across cleaned datasets.
The baseline repeats the final training week for the full horizon, without peeking at validation observations.
'''),
code('''
candidates = [
    {'family':'seasonal_naive', 'season':7},
    {'family':'sarima', 'order':[1,1,1], 'seasonal_order':[1,0,0,7]},
    {'family':'sarima', 'order':[1,0,1], 'seasonal_order':[1,1,0,7]},
    {'family':'prophet', 'changepoint_prior_scale':0.05},
    {'family':'prophet', 'changepoint_prior_scale':0.5},
]
rows, predictions = [], {}
for i, spec in enumerate(candidates):
    pred, info = forecast(train, valid.index, spec)
    predictions[i] = pred
    rows.append({'candidate':i, **spec, **metrics(valid, pred), **info})
scores = pd.DataFrame(rows)
display(scores)
scores.to_csv(OUT / 'validation_scores.csv', index=False)
chosen = {family: candidates[int(group.sort_values('RMSE').iloc[0]['candidate'])]
          for family, group in scores.groupby('family')}
(OUT / 'selected_models.json').write_text(json.dumps(chosen, indent=2))
'''),
code('''
ax = valid.plot(color='black', label='Observed validation', title='Fixed-origin 60-day validation forecast')
for family, group in scores.groupby('family'):
    idx = int(group.sort_values('RMSE').iloc[0]['candidate'])
    predictions[idx].plot(ax=ax, label=family)
ax.set_ylabel(contract['units']); ax.legend()
plt.tight_layout(); plt.savefig(OUT / '02_validation_forecasts.png', dpi=160); plt.show()
'''),
code('''
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
spec = chosen['sarima']
fitted = SARIMAX(train, order=tuple(spec['order']), seasonal_order=tuple(spec['seasonal_order']),
    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)
burn = max(14, fitted.loglikelihood_burn)
resid = fitted.resid.iloc[burn:]
display(acorr_ljungbox(resid, lags=[7,14,28], model_df=sum(spec['order'][::2])+sum(spec['seasonal_order'][:3:2]), return_df=True))
fitted.plot_diagnostics(figsize=(12, 8)); plt.tight_layout()
plt.savefig(OUT / '02_residual_diagnostics.png', dpi=160); plt.show()
'''),
md('''
## Member work and presentation validation
- Explain AR/MA/differencing and the seasonal period; tie choices to Member 1's evidence.
- Explain Prophet's trend, seasonality and changepoints. Distinguish model assumptions from observed findings.
- Add at least three expanding-window validation folds for stronger claims, keeping the final test locked.
- Investigate convergence warnings and residual autocorrelation; do not hide failed fits.
- Explain why a 60-day fixed-origin horizon may be harder than daily updated forecasts.
- Write a numerical comparison against the naive baseline, including model limitations and forecast uncertainty.
- Extend forecasts with intervals and assess coverage if time permits.

**Handoff to Member 3:** selected model JSON, evaluation code, validation table.
**Review Member 1:** verify timestamps, units, seasonality assumptions and split boundaries.
**Slides owned:** evaluation design; model explanations; validation comparison/diagnostics.
**Ready when:** every number has a saved table, the baseline is present, and no test data influenced selection.
''')])

save('03_member_anomalies_and_reforecasting.ipynb', [
md('''
# Member 3 — Anomaly detection, cleaning impact, and final synthesis
**Owner:** replace with name. **Reviewer:** Member 2.

Question: Do conservative anomaly-handling rules improve forecasting, and what might they erase?
Own two detector families (robust residual score + Local Outlier Factor), disagreement analysis,
validation-only cleaning selection, final re-forecasting, and recommendations.
LOF is chosen to avoid the Isolation Forest/One-class SVM restrictions in the older brief as well.
The current project requires at least two approaches; the older three-algorithm rubric is not assumed current.

No ground-truth anomaly labels exist in this export. Flags are candidates for investigation.
Never claim precision/recall or that a pollution spike is an error without independent evidence.
Run Notebooks 1 and 2 first. Missing/invalid-value preprocessing and anomaly handling are separate stages.
'''), setup,
code('''
from modeling import fill_training, metrics, forecast
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
daily = pd.read_csv(ROOT / 'data/processed/series.csv', parse_dates=['ds']).set_index('ds').asfreq('D')
selected = json.loads((OUT / 'selected_models.json').read_text())
contract = json.loads((ROOT / 'data/processed/contract.json').read_text())
train_raw = daily.loc[daily.split == 'train', 'y']
train = fill_training(train_raw)
valid = daily.loc[daily.split == 'validation', 'y']
'''),
md('''
## Two retrospective training-only detectors
Statistical: deviations from a shifted 28-day rolling median, standardized by median absolute deviation.
ML: LOF on robust-scaled level, first difference, and residual features. Fit only within each training prefix.
No validation/test observations enter these fits. Flags exclude imputed days and the 28-day warm-up.
The default thresholds are provisional: score > 3.5 and LOF contamination 2%.
LOF is retrospective here; it is not presented as a deployed real-time alerting system.
'''),
code('''
def detect(series, observed):
    baseline = series.shift(1).rolling(28, min_periods=14).median()
    residual = series - baseline
    center = residual.median()
    mad = (residual - center).abs().median()
    score = 0.6745 * (residual - center).abs() / max(float(mad), 1e-9)
    features = pd.DataFrame({'level':series, 'difference':series.diff(), 'residual':residual}).dropna()
    scaled = RobustScaler().fit_transform(features)
    lof = LocalOutlierFactor(n_neighbors=min(35, len(features)-1), contamination=0.02)
    ml = pd.Series(False, index=series.index)
    ml.loc[features.index] = lof.fit_predict(scaled) == -1
    eligible = observed.notna() & (np.arange(len(series)) >= 28)
    flags = pd.DataFrame({'statistical':score.gt(3.5) & eligible, 'ml':ml & eligible, 'score':score})
    flags['intersection'] = flags.statistical & flags.ml
    flags['union'] = flags.statistical | flags.ml
    return flags

def clean(series, flags):
    # Offline repair within the historical training prefix; no holdout values used.
    return series.mask(flags).interpolate(method='time', limit_direction='both').fillna(series.median())

flags = detect(train, train_raw)
display(flags[['statistical','ml','intersection','union']].sum())
display(pd.crosstab(flags.statistical, flags.ml))
flags.to_csv(OUT / 'training_anomaly_flags.csv')
ax = train.plot(color='grey', label='Training PM2.5', title='Candidate anomalies: investigate before removing')
for label, marker in [('statistical','x'), ('ml','o')]:
    plt.scatter(train.index[flags[label]], train[flags[label]], label=label, marker=marker, s=22)
ax.set_ylabel(contract['units']); ax.legend()
plt.tight_layout(); plt.savefig(OUT / '03_anomalies.png', dpi=160); plt.show()
display(pd.DataFrame({'y':train}).join(flags).loc[flags.union].sort_values('score', ascending=False).head(20))
'''),
md('''
## Choose a repair policy on validation, then freeze it
Compare no repair, statistical flags, and the intersection of both methods.
The intersection is conservative but can still remove genuine episodes.
Use the mean validation RMSE across SARIMA and Prophet to choose one common policy.
This is exploratory selection on a single holdout; report that limitation and add rolling validation for the final defense.
'''),
code('''
policy_rows = []
for policy in ['none', 'statistical', 'intersection']:
    repaired = train if policy == 'none' else clean(train, flags[policy])
    for family in ['sarima','prophet']:
        pred, info = forecast(repaired, valid.index, selected[family])
        policy_rows.append({'policy':policy, 'family':family, **metrics(valid,pred)})
policy_scores = pd.DataFrame(policy_rows)
display(policy_scores)
policy_scores.to_csv(OUT / 'cleaning_validation_scores.csv', index=False)
chosen_policy = policy_scores.groupby('policy').RMSE.mean().idxmin()
(OUT / 'cleaning_policy.json').write_text(json.dumps({'policy':chosen_policy, 'selection':'mean validation RMSE across SARIMA/Prophet'}))
print('Frozen policy:', chosen_policy)
'''),
md('''
## Final held-out test: identical timestamps and unchanged observed targets
Refit on train + validation after all choices are frozen. Recompute detectors only on that prefix.
Evaluate baseline, original SARIMA/Prophet, and repaired SARIMA/Prophet on the same observed test days.
Missing targets are excluded, never imputed for scoring. Keep extreme but valid test values.
If no repair wins validation, the selected-policy result is intentionally identical to the original;
the predeclared intersection experiment below still shows the required before/after cleaning comparison.
Do not select a new policy based on these test results.
'''),
code('''
history_raw = daily.loc[daily.split != 'test', 'y']
history = fill_training(history_raw)
test = daily.loc[daily.split == 'test', 'y']
assert test.notna().sum() >= 20, 'Insufficient observed test days.'
final_flags = detect(history, history_raw)
cleaned = history if chosen_policy == 'none' else clean(history, final_flags[chosen_policy])
rows, forecasts = [], pd.DataFrame({'actual':test})
for family, spec in selected.items():
    scenarios = [('original', history)]
    if family != 'seasonal_naive':
        scenarios += [('selected_policy',cleaned), ('intersection_experiment',clean(history,final_flags.intersection))]
    for stage, series in scenarios:
        pred, info = forecast(series, test.index, spec)
        label = family + '_' + stage
        forecasts[label] = pred
        rows.append({'model':family, 'stage':stage, **metrics(test,pred), **info})
results = pd.DataFrame(rows)
display(results)
results.to_csv(OUT / 'final_test_scores.csv', index=False)
forecasts.to_csv(OUT / 'final_test_forecasts.csv')
final_flags.to_csv(OUT / 'final_history_anomaly_flags.csv')
forecasts.plot(title='Final test — observed targets unchanged')
plt.ylabel(contract['units']); plt.tight_layout()
plt.savefig(OUT / '03_final_forecasts.png', dpi=160); plt.show()
comparison = results.pivot(index='model', columns='stage', values=['MAE','RMSE'])
display(comparison)
'''),
md('''
## Member work and presentation validation
- Inspect at least five flagged events and five detector disagreements using nearby observations.
- Separate instrument errors, repeated records, gaps, and plausible pollution episodes; document uncertainty.
- Explain why no labels means no measured precision/recall. Consider independently verified events or clearly labeled synthetic stress tests.
- Explain what LOF features mean, how scaling matters, and the effect of contamination assumptions.
- Report absolute and percentage RMSE/MAE changes; an increase is a valid finding, not a reason to hide a method.
- Discuss whether cleaning suppresses health-relevant extremes and whether a longer horizon changes conclusions.
- Write a final recommendation supported by saved tables, with limitations and proposed next steps.

**Review Member 2:** same forecast horizons, unchanged test targets, baseline, convergence and selection discipline.
**Slides owned:** detectors; disagreement examples; before/after results and recommendation.
**Team acceptance:** each person explains their own methods and one other member's result; all plotted results reproduce.
''')])
print('Created three notebooks.')
