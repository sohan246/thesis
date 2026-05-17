# src/sarima_model.py
import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.plotting_utils import plot_with_context


def _mape_ignore_zeros(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE that ignores y_true == 0 to avoid exploding percentages."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def run_sarima(
    df: pd.DataFrame,
    store_id: int = 1,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7),
    test_days: int = 30,
    keep_only_open_days: bool = True,
    fill_missing_sales_with_zero: bool = True,
    plot: bool = True,
):
    """
    SARIMA baseline for ONE store (seasonal univariate).
    Returns:
        model_fit, test_series, forecast_series,
        rmse, mae, mape
    """

    # 1) Filter store
    store_data = df[df["Store"] == store_id].copy().sort_values("Date")

    # 2) Optional: keep only open days
    if keep_only_open_days and "Open" in store_data.columns:
        store_data = store_data[store_data["Open"] == 1].copy()

    # 3) Proper datetime index
    store_data["Date"] = pd.to_datetime(store_data["Date"])
    store_data = store_data.set_index("Date").sort_index().asfreq("D")

    if fill_missing_sales_with_zero:
        store_data["Sales"] = store_data["Sales"].fillna(0)
    else:
        store_data = store_data.dropna(subset=["Sales"])

    ts = store_data["Sales"]

    # Safety: ensure enough data
    if len(ts) <= test_days + 30:
        raise ValueError(f"Not enough data for Store {store_id}. Have {len(ts)} rows, need > {test_days + 30}.")

    # 4) Train/test split
    train = ts.iloc[:-test_days]
    test = ts.iloc[-test_days:]

    # 5) Fit SARIMA
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    model_fit = model.fit(disp=False)

    # 6) Forecast
    forecast = model_fit.forecast(steps=test_days)
    forecast.index = test.index

    # 7) Evaluation metrics
    rmse = float(np.sqrt(mean_squared_error(test, forecast)))
    mae = float(mean_absolute_error(test, forecast))

    y_true = test.values
    y_pred = forecast.values

    # MAPE: ignore zeros in denominator
    denom = np.where(y_true == 0, np.nan, y_true)
    mape = float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100)

    # NEW: residual diagnostics
    residuals = y_true - y_pred
    me = float(np.mean(residuals))
    sigma = float(np.std(residuals, ddof=0))

    mean_y = float(np.mean(y_true)) if np.mean(y_true) != 0 else np.nan
    nmbe = float((me / mean_y) * 100) if mean_y and not np.isnan(mean_y) else np.nan

    under_pct = float(np.mean(y_pred < y_true) * 100)
    over_pct = float(np.mean(y_pred > y_true) * 100)

    print(f"\n[SARIMA] Store {store_id} order={order}, seasonal={seasonal_order}")
    print(f"   RMSE : {rmse:.4f}")
    print(f"   MAE  : {mae:.4f}")
    print(f"   MAPE : {mape:.2f}% (zeros ignored)")
    print(f"   ME   : {me:.4f}")
    print(f"   SIGMA: {sigma:.4f}")
    print(f"   NMBE : {nmbe:.2f}%")
    print(f"   Under%: {under_pct:.2f}%  Over%: {over_pct:.2f}%")

    # 8) Plot
    if plot:
        plot_with_context(
            train_y=train,
            test_y=test,
            pred_y=forecast,
            test_days=test_days,
            title=f"SARIMA Store {store_id} order={order} seasonal={seasonal_order}",
        )

    return model_fit, test, forecast, rmse, mae, mape, me, sigma, nmbe, under_pct, over_pct


def sarima_grid_search_small(
    df: pd.DataFrame,
    store_id: int = 1,
    test_days: int = 60,
    s: int = 7,
):
    """
    Small, thesis-friendly grid search to choose a reasonable SARIMA by AIC.
    """
    store_data = df[df["Store"] == store_id].copy().sort_values("Date")
    store_data = store_data[store_data["Open"] == 1].copy()
    store_data["Date"] = pd.to_datetime(store_data["Date"])
    store_data = store_data.set_index("Date").sort_index().asfreq("D")
    store_data["Sales"] = store_data["Sales"].fillna(0)
    ts = store_data["Sales"]

    train = ts.iloc[:-test_days]

    p_list = [0, 1]
    d_list = [1]
    q_list = [0, 1]
    P_list = [0, 1]
    D_list = [0, 1]
    Q_list = [0, 1]

    best = {"aic": np.inf, "order": None, "seasonal_order": None}

    for p in p_list:
        for d in d_list:
            for q in q_list:
                for P in P_list:
                    for D in D_list:
                        for Q in Q_list:
                            order = (p, d, q)
                            seasonal_order = (P, D, Q, s)
                            try:
                                model = SARIMAX(
                                    train,
                                    order=order,
                                    seasonal_order=seasonal_order,
                                    enforce_stationarity=False,
                                    enforce_invertibility=False,
                                )
                                fit = model.fit(disp=False)
                                if fit.aic < best["aic"]:
                                    best = {"aic": fit.aic, "order": order, "seasonal_order": seasonal_order}
                            except Exception:
                                continue

    print("Best SARIMA by AIC:", best)

    # IMPORTANT: run_sarima returns 6 values now
    model_fit, test, forecast, rmse, mae, mape, me, sigma, nmbe, under_pct, over_pct = run_sarima(
        df,
        store_id=store_id,
        order=best["order"],
        seasonal_order=best["seasonal_order"],
        test_days=test_days,
        plot=True,
    )
    return best, model_fit, test, forecast, rmse, mae, mape, me, sigma, nmbe, under_pct, over_pct