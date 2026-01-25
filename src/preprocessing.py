import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# -----------------------------
# Configuration
# -----------------------------

MAX_HOURS = 112  # cap gaming hours at 16h/day


# -----------------------------
# Feature definitions
# -----------------------------

NUMERIC_FEATURES = [
    "Hours",
    "SPIN_T",
    "SWL_T"
]

CATEGORICAL_FEATURES = [
    "Platform",
    "Playstyle"
]

EXCLUDED_COLUMNS = [
    "GAD_T",
    "anxiety_band",
    "GADE"
]


# -----------------------------
# Utility functions
# -----------------------------

def cap_hours(series: pd.Series) -> pd.Series:
    """Cap gaming hours to reduce outlier impact."""
    return series.clip(lower=0, upper=MAX_HOURS)


def add_log_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Add log-transformed hours feature."""
    df = df.copy()
    df["Hours"] = cap_hours(df["Hours"])
    df["log_hours"] = np.log1p(df["Hours"])
    return df


# -----------------------------
# Preprocessing pipeline
# -----------------------------

def build_preprocessor():
    """Create a sklearn preprocessing pipeline."""

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES + ["log_hours"]),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
        ]
    )

    return preprocessor


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering steps that must happen
    before sklearn preprocessing.
    """
    df = df.copy()

    # Drop excluded columns if present
    for col in EXCLUDED_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=col)

    df = add_log_hours(df)

    return df
