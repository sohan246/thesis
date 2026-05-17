# src/shap_explain.py
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


def run_shap_xgboost(
    model,
    X_test,
    feature_names=None,
    sample_size=2000,
    title_prefix="XGBoost SHAP"
):
    """
    SHAP plots on a sample of X_test:
      1) Bar plot: global importance (mean |SHAP|)
      2) Beeswarm: distribution + direction

    Returns:
      shap_values, X_sample
    """

    # Ensure DataFrame for labels
    if not isinstance(X_test, pd.DataFrame):
        X_test_df = pd.DataFrame(X_test, columns=feature_names)
    else:
        X_test_df = X_test.copy()

    # Sample for speed
    n = min(sample_size, len(X_test_df))
    X_sample = X_test_df.sample(n=n, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # ---- Bar Plot (Global importance)
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)

    # Fix title visibility (SHAP creates figure internally)
    plt.gcf().suptitle(f"{title_prefix} - Global Feature Importance (Bar)", y=1.02)
    plt.tight_layout()
    plt.show()

    # ---- Beeswarm plot (detailed effect)
    shap.summary_plot(shap_values, X_sample, show=True)

    return shap_values, X_sample


def shap_store_global_tables(
    model,
    X_store: pd.DataFrame,
    sample_size: int = 5000,
    random_state: int = 42
):
    """
    Exact SHAP numeric values for ONE store model.

    Returns TWO tables:
    1) mean_abs_table: mean(|SHAP|) per feature  -> "importance"
    2) mean_dir_table: mean(SHAP) per feature    -> "direction" (+/- effect)

    Use X_store = X_train_s1 for Store 1.
    """

    if not isinstance(X_store, pd.DataFrame):
        raise ValueError("X_store must be a pandas DataFrame with column names.")

    # Sample for speed (Store 1 is small anyway)
    if len(X_store) > sample_size:
        X_use = X_store.sample(n=sample_size, random_state=random_state)
    else:
        X_use = X_store.copy()

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_use)  # shape: (rows, features)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    mean_dir = shap_vals.mean(axis=0)

    mean_abs_table = pd.DataFrame({
        "feature": X_use.columns,
        "mean_abs_shap": mean_abs
    }).sort_values("mean_abs_shap", ascending=False)

    mean_dir_table = pd.DataFrame({
        "feature": X_use.columns,
        "mean_shap_direction": mean_dir
    }).sort_values("mean_shap_direction", ascending=False)

    return mean_abs_table, mean_dir_table


'''def save_shap_tables(mean_abs_table, mean_dir_table, prefix="store1"):
    """
    Saves SHAP tables into outputs/ folder.
    """
    import os
    os.makedirs("outputs", exist_ok=True)

    mean_abs_path = f"outputs/shap_{prefix}_mean_abs.csv"
    mean_dir_path = f"outputs/shap_{prefix}_mean_direction.csv"

    mean_abs_table.to_csv(mean_abs_path, index=False)
    mean_dir_table.to_csv(mean_dir_path, index=False)

    print("Saved:", mean_abs_path)
    print("Saved:", mean_dir_path)'''