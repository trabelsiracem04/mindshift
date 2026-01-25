# core/preprocessing.py

import numpy as np
import pandas as pd

MAX_HOURS = 112  # 16 hours/day cap (protect outliers)

def cap_hours(series: pd.Series) -> pd.Series:
    return series.clip(lower=0, upper=MAX_HOURS)

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stateless feature engineering:
    - cap Hours
    - add log_hours
    - add hours_bucket (optional categorical)
    """
    df = df.copy()

    if "Hours" in df.columns:
        df["Hours"] = cap_hours(pd.to_numeric(df["Hours"], errors="coerce"))
        df["log_hours"] = np.log1p(df["Hours"])
        df["hours_bucket"] = pd.cut(
            df["Hours"],
            bins=[-0.1, 5, 15, 30, 60, 112],
            labels=["0-5", "6-15", "16-30", "31-60", "60+"]
        )
    else:
        df["log_hours"] = np.nan
        df["hours_bucket"] = np.nan

    return df
