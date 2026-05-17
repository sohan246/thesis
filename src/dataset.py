# src/dataset.py
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

def load_data():
    """
    Load train, test, and store CSVs with proper dtypes
    """
    # Load train
    train = pd.read_csv(
        DATA_DIR / "train.csv",
        parse_dates=["Date"],
        dtype={"StateHoliday": "string"},
        low_memory=False
    )

    # Load test
    test = pd.read_csv(
        DATA_DIR / "test.csv",
        parse_dates=["Date"],
        dtype={"StateHoliday": "string"},
        low_memory=False
    )

    # Load store info
    store = pd.read_csv(
        DATA_DIR / "store.csv",
        dtype={
            "StoreType": "string",
            "Assortment": "string",
            "PromoInterval": "string"
        }
    )

    return train, test, store


def clean_data(df):
    """
    Clean dataset:
    - Fill numeric NaNs with 0
    - Fill string NaNs with "0"
    - Fill CompetitionDistance separately to avoid chained assignment
    """
    # CompetitionDistance median fill
    if "CompetitionDistance" in df.columns:
        df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())

    # Fill numeric columns with 0
    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    df[num_cols] = df[num_cols].fillna(0)

    # Fill string columns with "0"
    str_cols = df.select_dtypes(include=["string"]).columns
    df[str_cols] = df[str_cols].fillna("0")

    return df


def merge_store_info(df, store):
    """
    Merge store data with main dataframe
    """
    return df.merge(store, on="Store", how="left")
