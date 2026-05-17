# src/arima_model.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error



def test_stationarity(series: pd.Series, cutoff: float = 0.05) -> bool:
    """ADF test: p-value < cutoff => stationary."""
    result = adfuller(series.dropna(), autolag="AIC")
    p_value = result[1]
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {p_value:.4f}")
    if p_value < cutoff:
        print("Series is stationary")
        return True
    print("Series is non-stationary")
    return False


def run_arima(
    df: pd.DataFrame,
    store_id: int = 1,
    order=(5, 1, 0),
    test_days: int = 30,
    keep_only_open_days: bool = True,
):
    """
    ARIMA baseline for ONE store (univariate).
    Returns: model_fit, test_series, forecast_series, rmse
    """

    # 1) Filter store
    store_data = df[df["Store"] == store_id].copy()
    store_data = store_data.sort_values("Date")

    # 2) Optional: keep only open days (typical for demand-when-open forecasting)
    if keep_only_open_days and "Open" in store_data.columns:
        store_data = store_data[store_data["Open"] == 1].copy()

    # 3) Proper Date index + daily frequency (fixes "unsupported index" warnings)
    store_data["Date"] = pd.to_datetime(store_data["Date"])
    store_data = store_data.set_index("Date").sort_index()
    store_data = store_data.asfreq("D")

    # Fill missing days (closed/missing) as 0 sales
    store_data["Sales"] = store_data["Sales"].fillna(0)

    ts = store_data["Sales"]

    # 4) Stationarity check (informational)
    _ = test_stationarity(ts)

    # 5) Train/test split
    train = ts.iloc[:-test_days]
    test = ts.iloc[-test_days:]

    # 6) Fit ARIMA
    model = ARIMA(train, order=order)
    model_fit = model.fit()
    print(model_fit.summary())

    # 7) Forecast
    forecast = model_fit.forecast(steps=test_days)
    forecast.index = test.index  # align dates

    # 8) Evaluate
    rmse = float(np.sqrt(mean_squared_error(test, forecast)))
    print(f"RMSE: {rmse:.4f}")

    # 9) Plot
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train, label="Train")
    plt.plot(test.index, test, label="Actual")
    plt.plot(forecast.index, forecast, label="Forecast")
    plt.title(f"Store {store_id} ARIMA{order} Forecast")
    plt.legend()
    plt.show()

    return model_fit, test, forecast, rmse

