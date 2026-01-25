import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
ANXIETY_MODEL_PATH = MODELS_DIR / "anxiety_model.pkl"
CLUSTER_MODEL_PATH = MODELS_DIR / "cluster_model.pkl"
CLUSTER_SCALER_PATH = MODELS_DIR / "cluster_scaler.pkl"
CLUSTER_NAMES_PATH = MODELS_DIR / "cluster_names.json"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.txt"
CLUSTER_FEATURES_PATH = MODELS_DIR / "cluster_features.txt"


class ModelNotReadyError(RuntimeError):
    pass


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_feature_names(path: Path) -> list:
    """Load feature names from text file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    # Try different encodings
    for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
        try:
            with open(path, 'r', encoding=encoding) as f:
                features = [line.strip() for line in f if line.strip()]
            # Successfully read the file
            return features
        except UnicodeDecodeError:
            continue
    
    # If all encodings failed, raise an error
    raise UnicodeDecodeError(f"Could not decode file {path} with any known encoding")


# Load artifacts once (at import)
_preprocessor = None
_anxiety_model = None
_cluster_model = None
_cluster_scaler = None
_cluster_names = None
_feature_names = None
_cluster_feature_names = None


def load_artifacts():
    """Load all model artifacts."""
    global _preprocessor, _anxiety_model, _cluster_model, _cluster_scaler, _cluster_names
    global _feature_names, _cluster_feature_names
    
    print("Loading model artifacts...")
    
    # Load preprocessor
    if PREPROCESSOR_PATH.exists():
        _preprocessor = joblib.load(PREPROCESSOR_PATH)
        print(f"  ✓ Loaded preprocessor")
    else:
        print(f"  ✗ Preprocessor not found")
    
    # Load anxiety model
    if ANXIETY_MODEL_PATH.exists():
        _anxiety_model = joblib.load(ANXIETY_MODEL_PATH)
        print(f"  ✓ Loaded anxiety model")
    else:
        print(f"  ✗ Anxiety model not found")
    
    # Load cluster model
    if CLUSTER_MODEL_PATH.exists():
        _cluster_model = joblib.load(CLUSTER_MODEL_PATH)
        print(f"  ✓ Loaded cluster model")
    else:
        print(f"  ✗ Cluster model not found")
    
    # Load cluster scaler
    if CLUSTER_SCALER_PATH.exists():
        _cluster_scaler = joblib.load(CLUSTER_SCALER_PATH)
        print(f"  ✓ Loaded cluster scaler")
    else:
        print(f"  ✗ Cluster scaler not found")
    
    # Load cluster names
    if CLUSTER_NAMES_PATH.exists():
        _cluster_names = _load_json(CLUSTER_NAMES_PATH)
        print(f"  ✓ Loaded cluster names")
    else:
        print(f"  ✗ Cluster names not found")
    
    # Load feature names
    if FEATURE_NAMES_PATH.exists():
        _feature_names = _load_feature_names(FEATURE_NAMES_PATH)
        print(f"  ✓ Loaded feature names ({len(_feature_names)} features)")
    else:
        print(f"  ✗ Feature names not found")
    
    # Load cluster feature names
    if CLUSTER_FEATURES_PATH.exists():
        _cluster_feature_names = _load_feature_names(CLUSTER_FEATURES_PATH)
        print(f"  ✓ Loaded cluster feature names ({len(_cluster_feature_names)} features)")
    else:
        print(f"  ✗ Cluster feature names not found")
    
    print("Model artifacts loaded!")


# Load on import
try:
    load_artifacts()
except Exception as e:
    print(f"Warning: Could not load all artifacts: {e}")


def _ensure_loaded():
    """Ensure all models are loaded."""
    if _preprocessor is None or _anxiety_model is None:
        raise ModelNotReadyError("Anxiety prediction models not loaded. Run training scripts first.")
    
    if _cluster_model is None or _cluster_scaler is None or _cluster_names is None:
        raise ModelNotReadyError("Clustering models not loaded. Run training scripts first.")


def _align_features(df: pd.DataFrame, expected_features: list) -> pd.DataFrame:
    """
    Align DataFrame columns to match expected features.
    Adds missing columns with value 0, drops extra columns, and reorders.
    
    Args:
        df: DataFrame with processed features
        expected_features: List of feature names in the expected order
    
    Returns:
        DataFrame with aligned features
    """
    # Add missing columns with 0
    for feat in expected_features:
        if feat not in df.columns:
            df[feat] = 0
    
    # Select only expected features in the correct order
    df_aligned = df[expected_features].copy()
    
    return df_aligned


def _to_dataframe(user_input: dict) -> pd.DataFrame:
    """Convert user input dict to DataFrame matching training format."""
    
    # Expected fields from user (required)
    required_fields = ['Hours', 'Playstyle', 'SPIN_T', 'SWL_T', 'Age', 'Gender']
    
    for field in required_fields:
        if field not in user_input:
            raise KeyError(f"Missing required field: {field}")
    
    # Create dataframe with all fields the preprocessor expects
    # Note: The preprocessor expects these exact field names
    df = pd.DataFrame([{
        'Hours': float(user_input['Hours']),
        'earnings': str(user_input.get('earnings', 'I play for fun')),  # Default to casual play
        'whyplay': str(user_input.get('whyplay', 'having fun')),  # Default reason
        'streams': int(user_input.get('streams', 0)),  # Default: doesn't stream
        'Narcissism': int(user_input.get('Narcissism', 15)),  # Default: mid-range (scale is typically 0-40)
        'Age': int(user_input['Age']),
        'Work': str(user_input.get('Work', 'Employed')),  # Default employment status
        'Degree': str(user_input.get('Degree', 'Bachelor')),  # Default education level
        'Playstyle': str(user_input['Playstyle']).strip(),
        'Gender': str(user_input['Gender']).strip(),
        'SWL_T': float(user_input['SWL_T']),
        'SPIN_T': float(user_input['SPIN_T']),
        'GAD_T': 0  # Dummy value, will be removed during preprocessing
    }])
    
    return df


def predict_anxiety(user_input: dict) -> dict:
    """
    Predict anxiety level based on user input.
    
    Args:
        user_input: Dict with keys: Hours, Playstyle, SPIN_T, SWL_T, Age, Gender
                    Optional: earnings, whyplay, streams, Narcissism, Work, Degree
    
    Returns:
        Dict with anxiety_band, confidence, explanation, and disclaimer
    """
    _ensure_loaded()
    
    # Convert to DataFrame
    df = _to_dataframe(user_input)
    
    # Preprocess using the trained preprocessor
    # Note: fit_transform is used because the DataPreprocessor doesn't have a transform method
    df_processed = _preprocessor.fit_transform(df)
    
    # Remove target column if present
    if 'GAD_T' in df_processed.columns:
        df_processed = df_processed.drop('GAD_T', axis=1)
    
    # Align features to match what the model expects
    df_aligned = _align_features(df_processed, _feature_names)
    
    # Predict
    prediction = _anxiety_model.predict(df_aligned)[0]
    
    # Get confidence (probability)
    confidence = None
    if hasattr(_anxiety_model, 'predict_proba'):
        probas = _anxiety_model.predict_proba(df_aligned)[0]
        confidence = round(max(probas), 3)
    
    explanation = (
        "This result reflects associations observed in survey responses from similar users. "
        "It is informational and not a diagnosis; directionality and confounders cannot be inferred "
        "from cross-sectional data."
    )
    
    return {
        "anxiety_band": str(prediction),
        "confidence": confidence,
        "explanation": explanation,
        "disclaimer": "Not a diagnosis. Associations only; no causal claims."
    }


def predict_profile(user_input: dict) -> dict:
    """
    Predict gamer profile cluster based on user input.
    
    Args:
        user_input: Dict with keys: Hours, Playstyle, SPIN_T, SWL_T, Age, Gender
                    Optional: earnings, whyplay, streams, Narcissism, Work, Degree
    
    Returns:
        Dict with cluster_id, profile_name, profile_description, and disclaimer
    """
    _ensure_loaded()
    
    # Convert to DataFrame
    df = _to_dataframe(user_input)
    
    # Preprocess using the trained preprocessor
    # Note: fit_transform is used because the DataPreprocessor doesn't have a transform method
    df_processed = _preprocessor.fit_transform(df)
    
    # Remove target column if present
    if 'GAD_T' in df_processed.columns:
        df_processed = df_processed.drop('GAD_T', axis=1)
    
    # Align features to match what the cluster model expects
    df_aligned = _align_features(df_processed, _cluster_feature_names)
    
    # Scale using cluster scaler
    df_scaled = _cluster_scaler.transform(df_aligned)
    
    # Predict cluster
    cluster_id = int(_cluster_model.predict(df_scaled)[0])
    cluster_str = str(cluster_id)
    
    # Get cluster info
    if cluster_str in _cluster_names:
        cluster_info = _cluster_names[cluster_str]
        return {
            "cluster_id": cluster_id,
            "profile_name": cluster_info["name"],
            "profile_description": cluster_info["description"],
            "disclaimer": "Profiles are descriptive patterns, not diagnoses or fixed identities."
        }
    else:
        return {
            "cluster_id": cluster_id,
            "profile_name": f"Cluster {cluster_id}",
            "profile_description": "Gaming profile group",
            "disclaimer": "Profiles are descriptive patterns, not diagnoses or fixed identities."
        }



