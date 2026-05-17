# src/LinearRegression_model.py
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.plotting_utils import plot_with_context


def train_linear_regression(
    X_train,
    y_train,
    X_test,
    y_test,
    test_days: int = 60,
    title: str = "Linear Regression",
    plot: bool = True,
):
    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # --- metrics ---
    y_true = np.array(y_test)
    y_pred = np.array(preds)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    # MAPE: avoid divide-by-zero
    denom = np.where(y_true == 0, np.nan, y_true)
    mape = float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100)

    # NEW: residual diagnostics
    residuals = y_true - y_pred
    me = float(np.mean(residuals))                   # bias
    sigma = float(np.std(residuals, ddof=0))         # residual std dev

    mean_y = float(np.mean(y_true)) if np.mean(y_true) != 0 else np.nan
    nmbe = float((me / mean_y) * 100) if mean_y and not np.isnan(mean_y) else np.nan

    under_pct = float(np.mean(y_pred < y_true) * 100)
    over_pct = float(np.mean(y_pred > y_true) * 100)

    print(f"[Linear Regression] RMSE : {rmse:.4f}")
    print(f"[Linear Regression] MAE  : {mae:.4f}")
    print(f"[Linear Regression] MAPE : {mape:.2f}%")
    print(f"[Linear Regression] ME   : {me:.4f}")
    print(f"[Linear Regression] SIGMA: {sigma:.4f}")
    print(f"[Linear Regression] NMBE : {nmbe:.2f}%")
    print(f"[Linear Regression] Under%: {under_pct:.2f}%  Over%: {over_pct:.2f}%")

    if plot:
        plot_with_context(
            train_y=y_train,
            test_y=y_test,
            pred_y=preds,
            test_days=test_days,
            title=title,
        )

    # RETURN: add the new metrics
    return model, preds, rmse, mae, mape, me, sigma, nmbe, under_pct, over_pct