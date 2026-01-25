import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.data_loader import DataLoader
from research.preprocessor import DataPreprocessor
from research.modeling import ModelFactory

def train_anxiety_model():
    """Train anxiety classification model and save artifacts."""
    
    print("=" * 70)
    print("TRAINING ANXIETY CLASSIFICATION MODEL")
    print("=" * 70)
    
    # Paths
    DATA_PATH = PROJECT_ROOT / "data" / "raw" / "GamingStudy_data.csv"
    MODELS_DIR = PROJECT_ROOT / "models"
    MODELS_DIR.mkdir(exist_ok=True)
    
    # 1. Load data
    print("\n[1/5] Loading data...")
    loader = DataLoader(str(DATA_PATH))
    df = loader.load()
    print(f"    Loaded {len(df)} records")
    
    # 2. Preprocess data
    print("\n[2/5] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.fit_transform(df)
    print(f"    Processed shape: {df_processed.shape}")
    
    # 3. Prepare features and target
    print("\n[3/5] Preparing features and target...")
    
    # Create target variable (anxiety categories)
    y = df_processed['GAD_T']
    
    # Select features (exclude target and related columns)
    exclude_cols = ['GAD_T', 'GADE', 'GAD1', 'GAD2', 'GAD3', 'GAD4', 'GAD5', 'GAD6', 'GAD7']
    feature_cols = [col for col in df_processed.columns if col not in exclude_cols]
    X = df_processed[feature_cols]
    
    print(f"    Features: {X.shape[1]}")
    print(f"    Target distribution:\n{y.value_counts()}")
    
    # 4. Train models
    print("\n[4/5] Training models...")
    from sklearn.model_selection import train_test_split
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"    Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Train multiple models
    factory = ModelFactory(random_state=42)
    factory.create_models()
    factory.train_models(X_train, y_train)
    factory.evaluate_models(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # Get best model (highest test accuracy)
    results_df = factory.get_results_dataframe()
    
    # Handle different column name formats
    accuracy_col = 'test_accuracy' if 'test_accuracy' in results_df.columns else 'Test Accuracy'
    model_col = 'model' if 'model' in results_df.columns else 'Model'
    
    best_model_name = results_df.loc[results_df[accuracy_col].idxmax(), model_col]
    best_model = factory.models[best_model_name]
    
    print(f"\n    Best model: {best_model_name}")
    print(f"    Test accuracy: {results_df.loc[results_df[model_col] == best_model_name, accuracy_col].values[0]:.4f}")
    
    # 5. Save artifacts
    print("\n[5/5] Saving artifacts...")
    
    # Save preprocessor
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"    ✓ Saved preprocessor to {preprocessor_path}")
    
    # Save best model
    model_path = MODELS_DIR / "anxiety_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"    ✓ Saved model to {model_path}")
    
    # Save feature names
    feature_names_path = MODELS_DIR / "feature_names.txt"
    with open(feature_names_path, 'w') as f:
        f.write('\n'.join(feature_cols))
    print(f"    ✓ Saved feature names to {feature_names_path}")
    
    # Save model metadata
    metadata = {
        'model_type': best_model_name,
        'test_accuracy': float(results_df.loc[results_df[model_col] == best_model_name, accuracy_col].values[0]),
        'n_features': X.shape[1],
        'n_samples': len(df_processed),
        'target_classes': sorted([str(c) for c in y.unique()])
    }
    
    import json
    metadata_path = MODELS_DIR / "anxiety_model_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"    ✓ Saved metadata to {metadata_path}")
    
    print("\n" + "=" * 70)
    print("✓ ANXIETY MODEL TRAINING COMPLETE")
    print("=" * 70)
    
    return preprocessor, best_model


if __name__ == "__main__":
    train_anxiety_model()
