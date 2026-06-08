# Stock Price Forecasting with Gaussian Processes

This project implements a Gaussian Process (GP) regression model for stock price forecasting. It uses weekly stock price data to predict future prices with probabilistic uncertainty quantification, providing both point forecasts and 95% credible intervals.

## Capabilities

- Load and preprocess historical weekly stock price data (2011–2019)
- Exploratory Data Analysis (EDA) with time series plots, log-transformation, and autocorrelation analysis
- Gaussian Process regression with RBF + Periodic Exponential kernels to capture trend and weekly seasonality
- Linear mean function to model long-term price trends
- Log-transform stabilization for non-stationary variance
- 95% credible intervals for uncertainty quantification
- 1,000 posterior sample forecasts for probabilistic analysis
- Automated forecast visualization and CSV export

## Usage

### Prerequisites

Ensure the following Python packages are installed:
- `pandas`
- `numpy`
- `matplotlib`
- `statsmodels`
- `GPy`

### Terminal (macOS) Run Script

```bash
python3 gutierrez_stock_forecast.py
```

The script will:
1. Load `data_train_midterm_problem1.csv` and `data_test_midterm_problem1.csv`
2. Perform EDA and generate `eda_plot1.png`, `eda_plot2.png`, `eda_plot3.png`
3. Train a GP model optimized via marginal likelihood maximization
4. Forecast test period prices with 95% credible intervals
5. Save forecast samples to `gutierrez_forecast_midterm_problem1.csv`
6. Generate `forecast_plot.png`

## Use Cases

### Financial Forecasting
Model and forecast asset price trajectories with principled uncertainty estimates, supporting risk assessment and scenario analysis.

### Time Series Analysis
Demonstrate Gaussian Process regression on real-world non-stationary time series, including kernel selection, log-transformation, and expanding-window cross-validation strategy.

### Research and Education
Explore probabilistic forecasting methods for noisy, trending financial data. Illustrates the application of GPy for Bayesian non-parametric regression with composite kernels (RBF + Periodic Exponential).

## Research Purposes

Designed for research purposes in applying Gaussian Processes to stock price forecasting. Penn State University (PSU), IST 557 Data Mining. Fall 2025.
