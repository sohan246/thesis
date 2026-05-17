# src/xgboost_model.py
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from src.plotting_utils import plot_with_context


def train_xgboost(
    X_train,
    y_train,
    X_test,
    y_test,
    test_days: int = 60,
    title: str = "XGBoost",
    plot: bool = True,
    params: dict | None = None,
):
    default_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "objective": "reg:squarederror",
    }
    if params:
        default_params.update(params)

    model = XGBRegressor(**default_params)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # --- metrics ---
    y_true = np.array(y_test)
    y_pred = np.array(preds)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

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

    print(f"[XGBoost] RMSE : {rmse:.4f}")
    print(f"[XGBoost] MAE  : {mae:.4f}")
    print(f"[XGBoost] MAPE : {mape:.2f}%")
    print(f"[XGBoost] ME   : {me:.4f}")
    print(f"[XGBoost] SIGMA: {sigma:.4f}")
    print(f"[XGBoost] NMBE : {nmbe:.2f}%")
    print(f"[XGBoost] Under%: {under_pct:.2f}%  Over%: {over_pct:.2f}%")

    if plot:
        plot_with_context(
            train_y=y_train,
            test_y=y_test,
            pred_y=preds,
            test_days=test_days,
            title=title,
        )
    '''print("XGB returning:", len((model, preds, rmse, mae, mape, me, sigma, nmbe, under_pct, over_pct)))'''
    return model, preds, rmse, mae, mape, me, sigma, nmbe, under_pct, over_pct