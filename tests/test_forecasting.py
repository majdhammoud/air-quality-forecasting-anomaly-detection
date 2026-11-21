"""Behavioral checks for the shared Part 2/Part 3 forecast interface."""
import unittest
import numpy as np
import pandas as pd
from modeling import annual_fourier, forecast, metrics, fill_training


class ForecastContractTests(unittest.TestCase):
    def test_fourier_phase_survives_separate_train_and_future_calls(self):
        dates = pd.date_range('2023-12-15', periods=450)
        full = annual_fourier(dates, 3)
        joined = pd.concat([annual_fourier(dates[:365], 3), annual_fourier(dates[365:], 3)])
        pd.testing.assert_frame_equal(full, joined)

    def test_naive_does_not_use_future_observations(self):
        y = pd.Series(np.arange(400.), index=pd.date_range('2020-01-01', periods=400))
        dates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=60)
        pred, _ = forecast(y, dates, {'family': 'seasonal_naive', 'season': 365})
        np.testing.assert_array_equal(pred, np.arange(35., 95.))

    def test_missing_targets_excluded_but_missing_predictions_rejected(self):
        actual = pd.Series([1., np.nan, 5.])
        pred = pd.Series([2., 100., 3.])
        self.assertEqual(metrics(actual, pred)['n_observed'], 2)
        self.assertAlmostEqual(metrics(actual, pred)['RMSE'], np.sqrt(2.5))
        with self.assertRaises(ValueError):
            metrics(actual, pd.Series([2., 3., np.nan]))

    def test_invalid_forecast_dates_rejected(self):
        y = pd.Series(np.arange(20.), index=pd.date_range('2020-01-01', periods=20))
        with self.assertRaises(ValueError):
            forecast(y, pd.date_range('2020-01-25', periods=2), {'family':'seasonal_naive','season':7})

    def test_seasonal_imputation_uses_passed_prefix_and_preserves_observations(self):
        dates = pd.date_range('2020-01-01', '2021-12-31')
        y = pd.Series(dates.month.to_numpy(dtype=float), index=dates)
        y.loc['2021-07-10':'2021-07-20'] = np.nan
        filled = fill_training(y)
        self.assertEqual(filled.loc['2021-07-15'], 7.)
        pd.testing.assert_series_equal(filled[y.notna()], y[y.notna()])

    def test_annual_arima_and_log_transform_return_finite_original_scale(self):
        dates = pd.date_range('2020-01-01', periods=800)
        rng = np.random.default_rng(42)
        y = pd.Series(np.exp(3 + .3 * np.sin(np.arange(800) * 2*np.pi/365.25)
                             + rng.normal(0, .05, 800)) - 1, index=dates)
        future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=10)
        spec = {'family':'sarima', 'order':[1,0,0], 'seasonal_order':[0,0,0,0],
                'fourier_order':1, 'trend':'c', 'transform':'log1p'}
        pred, info = forecast(y, future, spec)
        self.assertTrue(np.isfinite(pred).all())
        self.assertGreater(pred.mean(), 5)  # inverted, not left on the log scale
        self.assertEqual(info['likelihood_scale'], 'log1p')


if __name__ == '__main__':
    unittest.main()
