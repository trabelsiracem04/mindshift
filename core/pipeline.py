# core/pipeline.py

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

NUMERIC_FEATURES = ["Hours", "log_hours", "SPIN_T", "SWL_T"]
CATEGORICAL_FEATURES = ["Platform", "Playstyle", "hours_bucket"]

def build_preprocessor():
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES)
        ]
    )

def build_model_pipeline(model):
    """
    Full pipeline: preprocessing + model.
    """
    preprocessor = build_preprocessor()
    return Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])
