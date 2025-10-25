import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import GPy  

# LOAD DATA
train_data = pd.read_csv('data_train_midterm_problem1.csv')
test_data = pd.read_csv('data_test_midterm_problem1.csv')

# CONVERT DATES TO DATETIME
train_data['date'] = pd.to_datetime(train_data['date'])
test_data['date'] = pd.to_datetime(test_data['date'])

# CREATE TIME INDEX: DAYS SINCE START
start_date = train_data['date'].min()
train_data['time'] = (train_data['date'] - start_date).dt.days
test_data['time'] = (test_data['date'] - start_date).dt.days

# EDA
print("EDA Summary:")
print(f"Training data: {len(train_data)} observations from {train_data['date'].min()} to {train_data['date'].max()}")
print(f"Stock price range: {train_data['stock_price'].min():.2f} to {train_data['stock_price'].max():.2f}")
print("The time series shows an overall upward trend with volatility, suggesting non-stationarity. Log-transformation may stabilize variance.")

# PLOT 1: ORIGINAL TIME SERIES
plt.figure(figsize=(12, 6))
plt.plot(train_data['date'], train_data['stock_price'], label='Stock Price')
plt.title('Stock Price Time Series')
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.legend()
plt.savefig('eda_plot1.png')
plt.show()

# PLOT 2: LOG-TRANSFORMED 
train_data['log_price'] = np.log(train_data['stock_price'])
plt.figure(figsize=(12, 6))
plt.plot(train_data['date'], train_data['log_price'], label='Log Stock Price')
plt.title('Log-Transformed Stock Price Time Series')
plt.xlabel('Date')
plt.ylabel('Log Stock Price')
plt.legend()
plt.savefig('eda_plot2.png')
plt.show()

# PLOT 3: ACF (SIMPLE AUTOCORRELATION)
from statsmodels.graphics.tsaplots import plot_acf
plot_acf(train_data['stock_price'], lags=50)
plt.title('Autocorrelation Function')
plt.savefig('eda_plot3.png')
plt.show()

# CROSS-VALIDATION DESCRIPTION
print("\nCross-Validation Approach:")
print("For time-series forecasting, use expanding window CV. For 5 folds:")
print("- Fold 1: Train on first 20% of data, test on next 20%")
print("- Fold 2: Train on first 40%, test on next 20%")
print("- And so on, ensuring no future data leaks into training.")

# MODEL SELECTION
print("\nModel Choices:")
print("Mean function: Linear in time to capture trend.")
print("Kernel: RBF (squared exponential) for smoothness + Periodic for weekly patterns.")
print("Hyperparameters optimized via marginal likelihood maximization using GPy.")

# PREPARE DATA FOR GP
X_train = train_data['time'].values.reshape(-1, 1)
y_train = train_data['log_price'].values.reshape(-1, 1)  # Model on log scale
X_test = test_data['time'].values.reshape(-1, 1)

# DEFINE GP MODEL
kernel = GPy.kern.RBF(1) + GPy.kern.PeriodicExponential(1, period=7)  # Weekly period
mean_func = GPy.mappings.Linear(1, 1)  # Linear mean
model = GPy.models.GPRegression(X_train, y_train, kernel=kernel, mean_function=mean_func)

# OPTIMIZE HYPERPARAMETERS
model.optimize(messages=True)

# PREDICTIONS
mu_train, var_train = model.predict(X_train)
mu_test, var_test = model.predict(X_test)

# CONVERT BACK TO ORIGINAL SCALE
mu_train_orig = np.exp(mu_train)
mu_test_orig = np.exp(mu_test)

# CREDIBLE INTERVALS (95%)
std_train = np.sqrt(var_train)
std_test = np.sqrt(var_test)
ci_lower_train = np.exp(mu_train - 1.96 * std_train)
ci_upper_train = np.exp(mu_train + 1.96 * std_train)
ci_lower_test = np.exp(mu_test - 1.96 * std_test)
ci_upper_test = np.exp(mu_test + 1.96 * std_test)

# VISUALIZATION
plt.figure(figsize=(14, 8))
plt.plot(train_data['date'], train_data['stock_price'], 'k.', alpha=0.5, label='Training Data')
plt.plot(train_data['date'], mu_train_orig, 'b-', alpha=0.7, label='Posterior Mean (Train)')
plt.fill_between(train_data['date'], ci_lower_train.flatten(), ci_upper_train.flatten(), color='blue', alpha=0.2, label='95% CI (Train)')
plt.plot(test_data['date'], mu_test_orig, 'r-', alpha=0.7, label='Posterior Mean (Test)')
plt.fill_between(test_data['date'], ci_lower_test.flatten(), ci_upper_test.flatten(), color='red', alpha=0.2, label='95% CI (Test)')
plt.title('GP Forecast with Posterior Mean and 95% CI')
plt.xlabel('Date')
plt.ylabel('Stock Price')
plt.legend()
plt.savefig('forecast_plot.png')
plt.show()

# GENERATE 1000 POSTERIOR SAMPLES
n_samples = 1000
samples_test = model.posterior_samples_f(X_test, size=n_samples).reshape(len(X_test), n_samples)
samples_test_orig = np.exp(samples_test)  # Back to original scale

# SAVE TO CVS
forecast_df = pd.DataFrame(samples_test_orig, index=test_data['date'])
forecast_df.to_csv('gutierrez_forecast_midterm_problem1.csv', index=False)

print("Forecast saved to gutierrez_forecast_midterm_problem1.csv")