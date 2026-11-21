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

def annual_fourier(dates, order, period=365.25):
    """Calendar-only regressors with a fixed origin, shared by fit and forecast."""
    if not isinstance(order, int) or order < 1:
        raise ValueError('Fourier order must be a positive integer')
    t = (pd.DatetimeIndex(dates) - pd.Timestamp('2000-01-01')).days.to_numpy()
    return pd.DataFrame({f'{kind}_{k}': function(2 * np.pi * k * t / period)
                         for k in range(1, order + 1)
                         for kind, function in [('sin', np.sin), ('cos', np.cos)]}, index=dates)

def transformed_training(train, spec):
    transform = spec.get('transform', 'none')
    if transform not in ('none', 'log1p'):
        raise ValueError(f'Unknown transform: {transform}')
    if transform == 'log1p':
        if (train < 0).any():
            raise ValueError('Log concentration models require nonnegative training values')
        return np.log1p(train)
    return train

def fit_sarima(train, spec):
    """ARIMA errors with optional annual Fourier regression (dynamic harmonic regression)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = transformed_training(train, spec)
    order = int(spec.get('fourier_order', 0))
    exog = annual_fourier(train.index, order) if order else None
    model = SARIMAX(y, exog=exog, order=tuple(spec['order']),
                    seasonal_order=tuple(spec.get('seasonal_order', [0, 0, 0, 0])),
                    trend=spec.get('trend', 'n'),
                    enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False, maxiter=300)
    if not fit.mle_retvals.get('converged', False):
        raise RuntimeError(f'ARIMA did not converge: {spec}; do not rank this failed fit.')
    return fit

def forecast(train, dates, spec):
    dates = pd.DatetimeIndex(dates)
    if train.empty or len(dates) == 0 or not np.isfinite(train).all():
        raise ValueError('Training and forecast dates must be nonempty; training must be finite')
    if not train.index.equals(pd.date_range(train.index[0], periods=len(train), freq='D')):
        raise ValueError('Training index must be unique, increasing and daily')
    expected = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=len(dates), freq='D')
    if not dates.equals(expected):
        raise ValueError('Forecast dates must immediately follow training at daily frequency')
    family = spec['family']
    info = {}
    if family == 'seasonal_naive':
        if len(train) < spec['season'] or spec['season'] < 1:
            raise ValueError('Insufficient history for seasonal naive')
        values = np.resize(train.iloc[-spec['season']:].to_numpy(), len(dates))
    elif family == 'sarima':
        fit = fit_sarima(train, spec)
        order = int(spec.get('fourier_order', 0))
        exog = annual_fourier(dates, order) if order else None
        values = fit.forecast(len(dates), exog=exog).to_numpy()
        info = {'AIC':float(fit.aic), 'BIC':float(fit.bic),
                'likelihood_scale':spec.get('transform', 'none')}
    elif family == 'prophet':
        from prophet import Prophet
        model = Prophet(weekly_seasonality=spec.get('weekly_seasonality', True),
                        yearly_seasonality=spec.get('yearly_seasonality', True), daily_seasonality=False,
                        seasonality_mode=spec.get('seasonality_mode', 'additive'),
                        changepoint_prior_scale=spec['changepoint_prior_scale'], uncertainty_samples=0)
        y = transformed_training(train, spec)
        model.fit(pd.DataFrame({'ds':train.index, 'y':y.to_numpy()}), seed=42)
        values = model.predict(pd.DataFrame({'ds':dates})).yhat.to_numpy()
    else:
        raise ValueError(f'Unknown family: {family}')
    if family != 'seasonal_naive' and spec.get('transform', 'none') == 'log1p':
        # Median-style point forecast, not a bias-corrected conditional mean.
        values = np.expm1(values)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite forecast')
    return pd.Series(values, index=dates, name=family), info
