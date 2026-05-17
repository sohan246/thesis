# src/experiments_splits.py
import os
import pandas as pd
import numpy as np

from src.LinearRegression_model import train_linear_regression
from src.xgboost_model import train_xgboost


def _safe_pct_impr(baseline, value):
    try:
        baseline = float(baseline)
        value = float(value)
        if baseline == 0 or np.isnan(baseline) or np.isnan(value):
            return np.nan
        return (baseline - value) / baseline * 100.0
    except Exception:
        return np.nan


def _safe_bias_reduction(baseline_bias, model_bias):
    try:
        b = abs(float(baseline_bias))
        m = abs(float(model_bias))
        if b == 0 or np.isnan(b) or np.isnan(m):
            return np.nan
        return (b - m) / b * 100.0
    except Exception:
        return np.nan


def add_improvement_columns_splits(df_res: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Experiment, Split), baseline = Linear Regression.
    Adds improvement columns for all models in that split (LR = 0%).
    """
    df = df_res.copy()

    for col in ["RMSE_impr_%", "MAE_impr_%", "MAPE_impr_%", "BiasRed_ME_%", "BiasRed_NMBE_%"]:
        if col not in df.columns:
            df[col] = np.nan

    for (exp, split), g in df.groupby(["Experiment", "Split"]):
        base = g[g["Model"] == "Linear Regression"]
        if base.empty:
            continue

        base_rmse = base["RMSE"].iloc[0]
        base_mae = base["MAE"].iloc[0]
        base_mape = base["MAPE(%)"].iloc[0]
        base_me = base["ME"].iloc[0]
        base_nmbe = base["NMBE(%)"].iloc[0]

        idx = g.index
        df.loc[idx, "RMSE_impr_%"] = df.loc[idx, "RMSE"].apply(lambda v: _safe_pct_impr(base_rmse, v))
        df.loc[idx, "MAE_impr_%"] = df.loc[idx, "MAE"].apply(lambda v: _safe_pct_impr(base_mae, v))
        df.loc[idx, "MAPE_impr_%"] = df.loc[idx, "MAPE(%)"].apply(lambda v: _safe_pct_impr(base_mape, v))

        df.loc[idx, "BiasRed_ME_%"] = df.loc[idx, "ME"].apply(lambda v: _safe_bias_reduction(base_me, v))
        df.loc[idx, "BiasRed_NMBE_%"] = df.loc[idx, "NMBE(%)"].apply(lambda v: _safe_bias_reduction(base_nmbe, v))

    return df


def run_experiments_A_cutoff_dates(df_all, X_all, y_all, cutoff_dates=("2015-05-01", "2015-06-01", "2015-07-01")):
    results = []

    for cd in cutoff_dates:
        split_date = pd.Timestamp(cd)
        train_mask = df_all["Date"] < split_date
        test_mask = df_all["Date"] >= split_date

        X_train, y_train = X_all[train_mask], y_all[train_mask]
        X_test, y_test = X_all[test_mask], y_all[test_mask]

        if len(X_test) == 0 or len(X_train) == 0:
            continue

        print(f"\n[A] Cutoff={cd} | Train={X_train.shape} Test={X_test.shape}")

        (_lr_model, _lr_preds, lr_rmse, lr_mae, lr_mape, lr_me, lr_sigma, lr_nmbe, lr_under, lr_over) = train_linear_regression(
            X_train, y_train, X_test, y_test,
            test_days=200,
            title=f"LR ALL cutoff={cd}",
            plot=False
        )

        (_xgb_model, _xgb_preds, xgb_rmse, xgb_mae, xgb_mape, xgb_me, xgb_sigma, xgb_nmbe, xgb_under, xgb_over) = train_xgboost(
            X_train, y_train, X_test, y_test,
            test_days=200,
            title=f"XGB ALL cutoff={cd}",
            plot=False
        )

        results.append({
            "Experiment": "A_cutoff", "Split": cd, "Model": "Linear Regression",
            "TrainRows": int(len(X_train)), "TestRows": int(len(X_test)),
            "RMSE": float(lr_rmse), "MAE": float(lr_mae), "MAPE(%)": float(lr_mape),
            "ME": float(lr_me), "SIGMA": float(lr_sigma), "NMBE(%)": float(lr_nmbe),
            "Under(%)": float(lr_under), "Over(%)": float(lr_over)
        })

        results.append({
            "Experiment": "A_cutoff", "Split": cd, "Model": "XGBoost",
            "TrainRows": int(len(X_train)), "TestRows": int(len(X_test)),
            "RMSE": float(xgb_rmse), "MAE": float(xgb_mae), "MAPE(%)": float(xgb_mape),
            "ME": float(xgb_me), "SIGMA": float(xgb_sigma), "NMBE(%)": float(xgb_nmbe),
            "Under(%)": float(xgb_under), "Over(%)": float(xgb_over)
        })

    return results


def run_experiments_B_last_N_days(df_all, X_all, y_all, horizons_days=(30, 60, 90)):
    results = []
    max_date = pd.to_datetime(df_all["Date"]).max()

    for h in horizons_days:
        split_date = max_date - pd.Timedelta(days=int(h))
        train_mask = df_all["Date"] < split_date
        test_mask = df_all["Date"] >= split_date

        X_train, y_train = X_all[train_mask], y_all[train_mask]
        X_test, y_test = X_all[test_mask], y_all[test_mask]

        if len(X_test) == 0 or len(X_train) == 0:
            continue

        print(f"\n[B] Last {h} days | SplitDate={split_date.date()} | Train={X_train.shape} Test={X_test.shape}")

        (_lr_model, _lr_preds, lr_rmse, lr_mae, lr_mape, lr_me, lr_sigma, lr_nmbe, lr_under, lr_over) = train_linear_regression(
            X_train, y_train, X_test, y_test,
            test_days=200,
            title=f"LR ALL last_{h}_days",
            plot=False
        )

        (_xgb_model, _xgb_preds, xgb_rmse, xgb_mae, xgb_mape, xgb_me, xgb_sigma, xgb_nmbe, xgb_under, xgb_over) = train_xgboost(
            X_train, y_train, X_test, y_test,
            test_days=200,
            title=f"XGB ALL last_{h}_days",
            plot=False
        )

        results.append({
            "Experiment": "B_lastNdays", "Split": f"last_{h}_days", "Model": "Linear Regression",
            "TrainRows": int(len(X_train)), "TestRows": int(len(X_test)),
            "RMSE": float(lr_rmse), "MAE": float(lr_mae), "MAPE(%)": float(lr_mape),
            "ME": float(lr_me), "SIGMA": float(lr_sigma), "NMBE(%)": float(lr_nmbe),
            "Under(%)": float(lr_under), "Over(%)": float(lr_over)
        })

        results.append({
            "Experiment": "B_lastNdays", "Split": f"last_{h}_days", "Model": "XGBoost",
            "TrainRows": int(len(X_train)), "TestRows": int(len(X_test)),
            "RMSE": float(xgb_rmse), "MAE": float(xgb_mae), "MAPE(%)": float(xgb_mape),
            "ME": float(xgb_me), "SIGMA": float(xgb_sigma), "NMBE(%)": float(xgb_nmbe),
            "Under(%)": float(xgb_under), "Over(%)": float(xgb_over)
        })

    return results


def run_all_split_experiments(
    df_all: pd.DataFrame,
    X_all: pd.DataFrame,
    y_all: pd.Series,
    cutoff_dates=("2015-05-01", "2015-06-01", "2015-07-01"),
    horizons_days=(30, 60, 90),
    save_path="outputs/split_experiments_results.csv",
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    rows = []
    rows += run_experiments_A_cutoff_dates(df_all, X_all, y_all, cutoff_dates=cutoff_dates)
    rows += run_experiments_B_last_N_days(df_all, X_all, y_all, horizons_days=horizons_days)

    df_res = pd.DataFrame(rows)

    if df_res.empty:
        df_res.to_csv(save_path, index=False)
        print(f"\nSaved split experiments to: {save_path}")
        return df_res

    # abs bias columns
    df_res["AbsME"] = df_res["ME"].abs()
    df_res["AbsNMBE"] = df_res["NMBE(%)"].abs()

    # improvement columns
    df_res = add_improvement_columns_splits(df_res)

    # rounding
    round_cols = [
        "RMSE", "MAE", "MAPE(%)",
        "ME", "AbsME",
        "SIGMA",
        "NMBE(%)", "AbsNMBE",
        "RMSE_impr_%", "MAE_impr_%", "MAPE_impr_%",
        "BiasRed_ME_%", "BiasRed_NMBE_%"
    ]
    for c in round_cols:
        if c in df_res.columns:
            df_res[c] = df_res[c].round(4)

    df_res.to_csv(save_path, index=False)
    print(f"\nSaved split experiments to: {save_path}")
    return df_res