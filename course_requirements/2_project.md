# Time Series Analysis project: Forecasting and Anomaly Detection

## Project Setup
- Group Size: 4 students per group.
- Deliverables:
  - Slides (for presentation).
- Code in a GitHub repository (Jupyter Notebook + README).
- Dataset: Each group will choose one dataset from a provided list of 4 datasets below


To avoid duplicates:
- Find the Teams post for this assignment.
- Reply under it with:
  - All 4 group members’ names
  - Chosen dataset name + link (from the provided list)

## Workflow
**Data Exploration**
- Visualize the time series.
- Handle missing values.
- Check stationarity (ADF test).
- Plot ACF/PACF.

**Decomposition**
- Apply classical decomposition (seasonal_decompose in statsmodels) and STL decomposition.
- Interpret trend, seasonality, residuals.

**Initial Forecasting**
- Fit ARIMA or SARIMA (based on seasonality).
- Fit Prophet.
- Evaluate using RMSE, MAE, and AIC/BIC (for ARIMA/SARIMA).

**Anomaly Detection**

Apply at least two methods:
- Statistical: Z-score, ARIMA residuals.
- ML approach
- (Optional) DL: Autoencoder or LSTM.

Visualize anomalies and discuss impact.

**Re-Forecasting After Cleaning**
- Remove or impute anomalies.
- Refit ARIMA/SARIMA and Prophet.
- Compare performance before vs after anomaly handling.

## Presentation

Slides summarizing:
- Dataset overview.
- Key findings (decomposition, stationarity).
- Forecast comparison (ARIMA vs Prophet).
- Anomaly detection results.
- Insights and recommendations.

## Dataset List

- Energy Consumption: UCI Household Power Consumption
- Web Traffic: Kaggle Web Traffic Time Series
- Air Quality: OpenAQ API
- Sensor Data: Kaggle IoT Sensor Dataset

## Evaluation Criteria

- Correct application of time series concepts.
- Model comparison and justification.
- Quality of anomaly detection and impact analysis.
- Clarity and professionalism of slides.
- GitHub repository structure and documentation
