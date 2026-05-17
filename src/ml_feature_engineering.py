# src/ml_feature_engineering.py
import pandas as pd
import numpy as np

def build_ml_dataset(train_path="data/train.csv", 
                     store_path="data/store.csv",
                     store_id=None):  # NEW parameter

    train = pd.read_csv(train_path, parse_dates=["Date"], low_memory=False)
    store = pd.read_csv(store_path, low_memory=False)

    df = train.merge(store, on="Store", how="left")

    # 🔴 Filter if store_id provided
    if store_id is not None:
        df = df[df["Store"] == store_id].copy()

    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    df = df[df["Open"] == 1].copy()

    # Handle missing values (simple)
    if "CompetitionDistance" in df.columns:
        df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())

    df["StateHoliday"] = df["StateHoliday"].astype(str)
    df["PromoInterval"] = df["PromoInterval"].fillna("None")

    # Time features
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    # Lag features per store (memory)
    df["Lag1"] = df.groupby("Store")["Sales"].shift(1)
    df["Lag7"] = df.groupby("Store")["Sales"].shift(7)

    # Rolling mean: shift(1) ensures no leakage
    df["Rolling7"] = (
        df.groupby("Store")["Sales"]
          .shift(1)
          .rolling(7)
          .mean()
          .reset_index(level=0, drop=True)
    )

    # Drop rows with NA from lag/rolling
    df = df.dropna(subset=["Lag1", "Lag7", "Rolling7"]).copy()

    # One-hot encoding for categorical features
    cat_cols = ["StoreType", "Assortment", "StateHoliday"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Feature list (NO Customers to avoid leakage)
    base_features = [
        "Store",  # store id helps ML learn store differences
        "Promo", "Promo2", "SchoolHoliday",
        "CompetitionDistance",
        "DayOfWeek", "Month", "Year", "IsWeekend",
        "Lag1", "Lag7", "Rolling7",
    ]

    one_hot_cols = [c for c in df.columns if c.startswith(("StoreType_", "Assortment_", "StateHoliday_"))]
    features = base_features + one_hot_cols

    X = df[features]
    y = df["Sales"]

    return df, X, y, features