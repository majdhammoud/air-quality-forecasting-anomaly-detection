"""Shared evaluation contract: reused before and after anomaly handling."""
import numpy as np
import pandas as pd

def fill_training(y, short_gap=3):
    """Gaps of <= short_gap days: linear interpolation. Longer gaps: that calendar month's median.
    Medians come only from the series passed in (the training prefix), so nothing leaks from the future."""
    if not y.notna().any():
        raise ValueError('No observed training values')
    y = y.asfreq('D')
    missing = y.isna()
    run_id = (missing != missing.shift()).cumsum()
    gap_len = missing.groupby(run_id).transform('sum').where(missing, 0)
    interpolated = y.interpolate(method='time', limit_area='inside')
    filled = y.where(~(missing & (gap_len <= short_gap)), interpolated)
    return filled.fillna(y.groupby(y.index.month).transform('median'))

def metrics(actual, prediction):
    pair = pd.concat([actual.rename('actual'), prediction.rename('pred')], axis=1)
    if pair.loc[pair.actual.notna(), 'pred'].isna().any():
        raise ValueError('Missing predictions at observed evaluation timestamps')
    pair = pair.dropna()
    if pair.empty:
        raise ValueError('No observed evaluation targets')
    error = pair.actual - pair.pred
    return {'MAE':float(error.abs().mean()), 'RMSE':float(np.sqrt((error**2).mean())), 'n_observed':len(pair)}

def forecast(train, dates, spec):
    assert train.index[-1] < dates[0]
    assert dates[0] == train.index[-1] + pd.Timedelta(days=1)
    family = spec['family']
    info = {}
    if family == 'seasonal_naive':
        values = np.resize(train.iloc[-spec['season']:].to_numpy(), len(dates))
    elif family == 'sarima':
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        model = SARIMAX(train, order=tuple(spec['order']), seasonal_order=tuple(spec['seasonal_order']),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit = model.fit(disp=False, maxiter=200)
        if not fit.mle_retvals.get('converged', False):
            raise RuntimeError(f'SARIMA did not converge: {spec}; revise on validation before scoring test.')
        values = fit.forecast(len(dates)).to_numpy()
        info = {'AIC':float(fit.aic), 'BIC':float(fit.bic)}
    elif family == 'prophet':
        from prophet import Prophet
        model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False,
                        changepoint_prior_scale=spec['changepoint_prior_scale'], uncertainty_samples=0)
        model.fit(pd.DataFrame({'ds':train.index, 'y':train.to_numpy()}), seed=42)
        values = model.predict(pd.DataFrame({'ds':dates})).yhat.to_numpy()
    else:
        raise ValueError(f'Unknown family: {family}')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite forecast')
    return pd.Series(values, index=dates, name=family), info
