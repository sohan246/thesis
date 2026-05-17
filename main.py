# main.py
import pandas as pd
import numpy as np
import os

from src.inventory_simulation import compare_inventory_models
from src.sarima_model import run_sarima
from src.ml_feature_engineering import build_ml_dataset
from src.LinearRegression_model import train_linear_regression
from src.xgboost_model import train_xgboost
from src.shap_explain import run_shap_xgboost, shap_store_global_tables
from src.experiments_splits import run_all_split_experiments


def _safe_pct_impr(baseline, value):
    """(baseline - value)/baseline *100; safe for 0/nan."""
    try:
        baseline = float(baseline)
        value = float(value)
        if baseline == 0 or np.isnan(baseline) or np.isnan(value):
            return np.nan
        return (baseline - value) / baseline * 100.0
    except Exception:
        return np.nan


def _safe_bias_reduction(baseline_bias, model_bias):
    """Bias reduction based on absolute value: (|base|-|model|)/|base| *100"""
    try:
        b = abs(float(baseline_bias))
        m = abs(float(model_bias))
        if b == 0 or np.isnan(b) or np.isnan(m):
            return np.nan
        return (b - m) / b * 100.0
    except Exception:
        return np.nan


def add_improvement_columns_summary(df_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Baselines:
      - Store 1: SARIMA
      - All Stores: Linear Regression
      - First 10 Stores (avg): SARIMA

    Adds:
      RMSE_impr_%, MAE_impr_%, MAPE_impr_%, SIGMA_impr_%,
      BiasRed_ME_%, BiasRed_NMBE_%.
    """
    df = df_summary.copy()

    for col in [
        "RMSE_impr_%", "MAE_impr_%", "MAPE_impr_%",
        "SIGMA_impr_%", "BiasRed_ME_%", "BiasRed_NMBE_%"
    ]:
        if col not in df.columns:
            df[col] = np.nan

    def apply_scope(scope_name: str, baseline_model: str):
        scope_mask = df["Scope"] == scope_name
        base_row = df[scope_mask & (df["Model"] == baseline_model)]
        if base_row.empty:
            return

        base_rmse = base_row["RMSE"].iloc[0]
        base_mae = base_row["MAE"].iloc[0]
        base_mape = base_row["MAPE(%)"].iloc[0]
        base_sigma = base_row["SIGMA"].iloc[0] if "SIGMA" in base_row.columns else np.nan
        base_me = base_row["ME"].iloc[0] if "ME" in base_row.columns else np.nan
        base_nmbe = base_row["NMBE(%)"].iloc[0] if "NMBE(%)" in base_row.columns else np.nan

        idx = df[scope_mask].index

        df.loc[idx, "RMSE_impr_%"] = df.loc[idx, "RMSE"].apply(lambda v: _safe_pct_impr(base_rmse, v))
        df.loc[idx, "MAE_impr_%"] = df.loc[idx, "MAE"].apply(lambda v: _safe_pct_impr(base_mae, v))
        df.loc[idx, "MAPE_impr_%"] = df.loc[idx, "MAPE(%)"].apply(lambda v: _safe_pct_impr(base_mape, v))

        if "SIGMA" in df.columns:
            df.loc[idx, "SIGMA_impr_%"] = df.loc[idx, "SIGMA"].apply(lambda v: _safe_pct_impr(base_sigma, v))

        if "ME" in df.columns:
            df.loc[idx, "BiasRed_ME_%"] = df.loc[idx, "ME"].apply(lambda v: _safe_bias_reduction(base_me, v))

        if "NMBE(%)" in df.columns:
            df.loc[idx, "BiasRed_NMBE_%"] = df.loc[idx, "NMBE(%)"].apply(lambda v: _safe_bias_reduction(base_nmbe, v))

    apply_scope("Store 1", "SARIMA")
    apply_scope("All Stores", "Linear Regression")
    apply_scope("First 10 Stores (avg)", "SARIMA")

    return df


def load_raw_train():
    return pd.read_csv("data/train.csv", parse_dates=["Date"], low_memory=False)


def safe_round(x, nd=4):
    try:
        return round(float(x), nd)
    except Exception:
        return x


if __name__ == "__main__":
    # ----------------------------
    # 0) Load raw data (for SARIMA)
    # ----------------------------
    df_raw = load_raw_train()

    # ----------------------------
    # 1) SARIMA baseline (Store 1)
    # ----------------------------
    test_days_store1 = 60
    (
        sarima_fit,
        sarima_test,
        sarima_forecast,
        sarima_rmse,
        sarima_mae,
        sarima_mape,
        sarima_me,
        sarima_sigma,
        sarima_nmbe,
        sarima_under,
        sarima_over,
    ) = run_sarima(
        df_raw,
        store_id=1,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        test_days=test_days_store1,
        plot=True,
    )

    # ----------------------------
    # 2) ML dataset for ALL stores
    # ----------------------------
    df_all, X_all, y_all, _ = build_ml_dataset(store_id=None)

    split_date = pd.Timestamp("2015-06-01")
    train_mask_all = df_all["Date"] < split_date
    test_mask_all = df_all["Date"] >= split_date

    X_train_all, y_train_all = X_all[train_mask_all], y_all[train_mask_all]
    X_test_all, y_test_all = X_all[test_mask_all], y_all[test_mask_all]

    print("ML Train shape (ALL):", X_train_all.shape, "ML Test shape (ALL):", X_test_all.shape)

    plot_horizon_all = 200

    # ----------------------------
    # 3) Linear Regression (ALL stores)
    # ----------------------------
    (
        lr_model_all,
        lr_preds_all,
        lr_rmse_all,
        lr_mae_all,
        lr_mape_all,
        lr_me_all,
        lr_sigma_all,
        lr_nmbe_all,
        lr_under_all,
        lr_over_all,
    ) = train_linear_regression(
        X_train_all,
        y_train_all,
        X_test_all,
        y_test_all,
        test_days=plot_horizon_all,
        title="Linear Regression (ALL stores) – visual sample",
        plot=True,
    )

    # ----------------------------
    # 4) XGBoost (ALL stores)
    # ----------------------------
    (
        xgb_model_all,
        xgb_preds_all,
        xgb_rmse_all,
        xgb_mae_all,
        xgb_mape_all,
        xgb_me_all,
        xgb_sigma_all,
        xgb_nmbe_all,
        xgb_under_all,
        xgb_over_all,
    ) = train_xgboost(
        X_train_all,
        y_train_all,
        X_test_all,
        y_test_all,
        test_days=plot_horizon_all,
        title="XGBoost (ALL stores) – visual sample",
        plot=True,
    )

    shap_values, X_shap_sample = run_shap_xgboost(
        model=xgb_model_all,
        X_test=X_test_all,
        feature_names=list(X_train_all.columns),
        sample_size=2000,
        title_prefix="XGBoost (ALL stores)",
    )

    # ----------------------------
    # 5) ML dataset for Store 1
    # ----------------------------
    df_s1, X_s1, y_s1, _ = build_ml_dataset(store_id=1)

    X_train_s1 = X_s1.iloc[:-test_days_store1]
    y_train_s1 = y_s1.iloc[:-test_days_store1]
    X_test_s1 = X_s1.iloc[-test_days_store1:]
    y_test_s1 = y_s1.iloc[-test_days_store1:]

    print("Store 1 ML Train:", X_train_s1.shape, "Store 1 ML Test:", X_test_s1.shape)

    # ----------------------------
    # 6) Linear Regression (Store 1)
    # ----------------------------
    (
        lr_model_s1,
        lr_preds_s1,
        lr_rmse_s1,
        lr_mae_s1,
        lr_mape_s1,
        lr_me_s1,
        lr_sigma_s1,
        lr_nmbe_s1,
        lr_under_s1,
        lr_over_s1,
    ) = train_linear_regression(
        X_train_s1,
        y_train_s1,
        X_test_s1,
        y_test_s1,
        test_days=test_days_store1,
        title="Linear Regression (Store 1)",
        plot=True,
    )

    # ----------------------------
    # 7) XGBoost (Store 1)
    # ----------------------------
    (
        xgb_model_s1,
        xgb_preds_s1,
        xgb_rmse_s1,
        xgb_mae_s1,
        xgb_mape_s1,
        xgb_me_s1,
        xgb_sigma_s1,
        xgb_nmbe_s1,
        xgb_under_s1,
        xgb_over_s1,
    ) = train_xgboost(
        X_train_s1,
        y_train_s1,
        X_test_s1,
        y_test_s1,
        test_days=test_days_store1,
        title="XGBoost (Store 1)",
        plot=True,
    )

    mean_abs_s1, mean_dir_s1 = shap_store_global_tables(
        model=xgb_model_s1,
        X_store=X_train_s1,
    )

    print("\n=== Store 1 SHAP Global Importance (mean |SHAP|) ===")
    print(mean_abs_s1.head(15))

    print("\n=== Store 1 SHAP Direction (mean SHAP) ===")
    print(mean_dir_s1.head(15))

    # ----------------------------
    # 8) Multi-store SARIMA average (first 10 stores)
    # ----------------------------
    print("\n===== MULTI-STORE SARIMA (First 10 Stores) =====")
    store_ids = df_raw["Store"].unique()[:10]

    sarima_rmses, sarima_maes, sarima_mapes = [], [], []
    sarima_mes, sarima_sigmas, sarima_nmbes = [], [], []
    sarima_unders, sarima_overs = [], []

    for sid in store_ids:
        try:
            (
                _fit,
                _test,
                _forecast,
                rmse,
                mae,
                mape,
                me,
                sigma,
                nmbe,
                underp,
                overp,
            ) = run_sarima(
                df_raw,
                store_id=sid,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 7),
                test_days=test_days_store1,
                plot=False,
            )

            sarima_rmses.append(rmse)
            sarima_maes.append(mae)
            sarima_mapes.append(mape)
            sarima_mes.append(me)
            sarima_sigmas.append(sigma)
            sarima_nmbes.append(nmbe)
            sarima_unders.append(underp)
            sarima_overs.append(overp)

        except Exception as e:
            print(f"Store {sid} failed:", e)

    def safe_mean(lst):
        return float(np.mean(lst)) if len(lst) else float("nan")

    avg_sarima_rmse = safe_mean(sarima_rmses)
    avg_sarima_mae = safe_mean(sarima_maes)
    avg_sarima_mape = safe_mean(sarima_mapes)
    avg_sarima_me = safe_mean(sarima_mes)
    avg_sarima_sigma = safe_mean(sarima_sigmas)
    avg_sarima_nmbe = safe_mean(sarima_nmbes)
    avg_sarima_under = safe_mean(sarima_unders)
    avg_sarima_over = safe_mean(sarima_overs)

    # ----------------------------
    # 9) EXTRA EXPERIMENTS (A + B)
    # ----------------------------
    split_results = run_all_split_experiments(
        df_all=df_all,
        X_all=X_all,
        y_all=y_all,
        cutoff_dates=("2015-05-01", "2015-06-01"),
        horizons_days=(30, 60),
        save_path="outputs/split_experiments_results.csv",
    )

    print("\n===== SPLIT EXPERIMENTS (A+B) =====")
    print(split_results.to_string(index=False))

    # ----------------------------
    # 10) BUILD SUMMARY TABLE
    # ----------------------------
    rows_store1 = [
        {"Scope": "Store 1", "Model": "SARIMA", "RMSE": sarima_rmse, "MAE": sarima_mae, "MAPE(%)": sarima_mape,
         "ME": sarima_me, "SIGMA": sarima_sigma, "NMBE(%)": sarima_nmbe, "Under(%)": sarima_under, "Over(%)": sarima_over},

        {"Scope": "Store 1", "Model": "Linear Regression", "RMSE": lr_rmse_s1, "MAE": lr_mae_s1, "MAPE(%)": lr_mape_s1,
         "ME": lr_me_s1, "SIGMA": lr_sigma_s1, "NMBE(%)": lr_nmbe_s1, "Under(%)": lr_under_s1, "Over(%)": lr_over_s1},

        {"Scope": "Store 1", "Model": "XGBoost", "RMSE": xgb_rmse_s1, "MAE": xgb_mae_s1, "MAPE(%)": xgb_mape_s1,
         "ME": xgb_me_s1, "SIGMA": xgb_sigma_s1, "NMBE(%)": xgb_nmbe_s1, "Under(%)": xgb_under_s1, "Over(%)": xgb_over_s1},
    ]

    rows_all = [
        {"Scope": "All Stores", "Model": "Linear Regression", "RMSE": lr_rmse_all, "MAE": lr_mae_all, "MAPE(%)": lr_mape_all,
         "ME": lr_me_all, "SIGMA": lr_sigma_all, "NMBE(%)": lr_nmbe_all, "Under(%)": lr_under_all, "Over(%)": lr_over_all},

        {"Scope": "All Stores", "Model": "XGBoost", "RMSE": xgb_rmse_all, "MAE": xgb_mae_all, "MAPE(%)": xgb_mape_all,
         "ME": xgb_me_all, "SIGMA": xgb_sigma_all, "NMBE(%)": xgb_nmbe_all, "Under(%)": xgb_under_all, "Over(%)": xgb_over_all},
    ]

    rows_sarima10 = [
        {"Scope": "First 10 Stores (avg)", "Model": "SARIMA", "RMSE": avg_sarima_rmse, "MAE": avg_sarima_mae, "MAPE(%)": avg_sarima_mape,
         "ME": avg_sarima_me, "SIGMA": avg_sarima_sigma, "NMBE(%)": avg_sarima_nmbe, "Under(%)": avg_sarima_under, "Over(%)": avg_sarima_over},
    ]

    df_summary = pd.DataFrame(rows_store1 + rows_all + rows_sarima10)

    # abs bias columns
    df_summary["AbsME"] = df_summary["ME"].abs()
    df_summary["AbsNMBE"] = df_summary["NMBE(%)"].abs()

    # improvement columns
    df_summary = add_improvement_columns_summary(df_summary)

    df_print = df_summary.copy()
    cols_round_4 = [
        "RMSE", "MAE", "MAPE(%)",
        "ME", "AbsME",
        "SIGMA",
        "NMBE(%)", "AbsNMBE",
        "RMSE_impr_%", "MAE_impr_%", "MAPE_impr_%",
        "SIGMA_impr_%",
        "BiasRed_ME_%", "BiasRed_NMBE_%"
    ]

    for c in cols_round_4:
        if c in df_print.columns:
            df_print[c] = df_print[c].apply(lambda v: safe_round(v, 4))

    print("\n===== SUMMARY TABLE (Auto) =====")
    print(df_print.to_string(index=False))

    os.makedirs("outputs", exist_ok=True)
    df_summary.to_csv("outputs/model_comparison_summary.csv", index=False)
    print("\nSaved: outputs/model_comparison_summary.csv")
    # ----------------------------
    # 11) INVENTORY SIMULATION (Store 1)
    # ----------------------------
    inventory_models = {
        "SARIMA": {
            "actual": sarima_test.values,
            "forecast": sarima_forecast.values,
            "sigma": sarima_sigma,
        },
        "Linear Regression": {
            "actual": y_test_s1.values,
            "forecast": lr_preds_s1,
            "sigma": lr_sigma_s1,
        },
        "XGBoost": {
            "actual": y_test_s1.values,
            "forecast": xgb_preds_s1,
            "sigma": xgb_sigma_s1,
        },
    }

    inventory_summary, inventory_daily = compare_inventory_models(
        model_dict=inventory_models,
        lead_time_days=5,
        z_value=1.65,         # 95% service level
        initial_inventory=20000,
    )

    # round for clean display
    inventory_print = inventory_summary.copy()
    for c in inventory_print.columns:
        if c != "Model":
            inventory_print[c] = inventory_print[c].apply(lambda v: safe_round(v, 4))

    print("\n===== INVENTORY SIMULATION (STORE 1) =====")
    print(inventory_print.to_string(index=False))

    # save outputs
    inventory_summary.to_csv("outputs/inventory_simulation_summary.csv", index=False)
    inventory_daily["SARIMA"].to_csv("outputs/inventory_daily_sarima.csv", index=False)
    inventory_daily["Linear Regression"].to_csv("outputs/inventory_daily_linear.csv", index=False)
    inventory_daily["XGBoost"].to_csv("outputs/inventory_daily_xgboost.csv", index=False)

    print("\nSaved: outputs/inventory_simulation_summary.csv")

    # ----------------------------
    # 12) Final comparisons
    # ----------------------------
    print("\n===== STORE 1 (CLEAN COMPARISON) =====")
    print(f"SARIMA RMSE (Store 1)              : {sarima_rmse:.4f}")
    print(f"Linear Regression RMSE (Store 1)   : {lr_rmse_s1:.4f}")
    print(f"XGBoost RMSE (Store 1)             : {xgb_rmse_s1:.4f}")

    print("\n===== ALL STORES (PRACTICAL) =====")
    print(f"Avg SARIMA RMSE (First 10 stores)  : {avg_sarima_rmse:.4f}")
    print(f"Linear Regression RMSE (All)       : {lr_rmse_all:.4f}")
    print(f"XGBoost RMSE (All)                 : {xgb_rmse_all:.4f}")