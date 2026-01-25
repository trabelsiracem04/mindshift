import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.data_loader import DataLoader
from research.preprocessor import DataPreprocessor
from research.clustering import KMeansClustering

def train_clustering_model():
    """Train clustering model and save artifacts."""
    
    print("=" * 70)
    print("TRAINING CLUSTERING MODEL")
    print("=" * 70)
    
    # Paths
    DATA_PATH = PROJECT_ROOT / "data" / "raw" / "GamingStudy_data.csv"
    MODELS_DIR = PROJECT_ROOT / "models"
    MODELS_DIR.mkdir(exist_ok=True)
    
    # 1. Load and preprocess data
    print("\n[1/4] Loading and preprocessing data...")
    loader = DataLoader(str(DATA_PATH))
    df = loader.load()
    
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.fit_transform(df)
    
    # Save processed data temporarily for clustering
    temp_processed_path = PROJECT_ROOT / "processed_data_temp.csv"
    df_processed.to_csv(temp_processed_path, index=False)
    print(f"    Processed {len(df_processed)} records")
    
    # 2. Run clustering
    print("\n[2/4] Running K-Means clustering...")
    clusterer = KMeansClustering(processed_data_path=str(temp_processed_path))
    
    # Load and prepare data
    clusterer.load_data()
    clusterer.select_features()
    clusterer.scale_features()
    
    # Find optimal k (optional - for analysis)
    print("\n    Finding optimal number of clusters...")
    try:
        clusterer.find_optimal_k(k_range=range(2, 8))
    except Exception as e:
        print(f"    Warning: Could not generate plots: {e}")
    
    # Fit with chosen number of clusters
    n_clusters = 3  # Set to 3 clusters
    clusterer.fit(n_clusters=n_clusters)
    
    # 3. Analyze and label clusters
    print("\n[3/4] Analyzing clusters...")
    clusterer.analyze_clusters()
    clusterer.label_clusters()
    
    # 4. Save artifacts
    print("\n[4/4] Saving artifacts...")
    
    # Save clustering model
    cluster_model_path = MODELS_DIR / "cluster_model.pkl"
    joblib.dump(clusterer.kmeans, cluster_model_path)
    print(f"    ✓ Saved cluster model to {cluster_model_path}")
    
    # Save scaler
    scaler_path = MODELS_DIR / "cluster_scaler.pkl"
    joblib.dump(clusterer.scaler, scaler_path)
    print(f"    ✓ Saved scaler to {scaler_path}")
    
    # Note: cluster_names.json is kept as-is (not overwritten)
    print(f"    ✓ Keeping existing cluster names in models/cluster_names.json")
    
    # Save feature columns used for clustering
    feature_cols_path = MODELS_DIR / "cluster_features.txt"
    with open(feature_cols_path, 'w') as f:
        feature_cols = [col for col in clusterer.df_selected.columns if col not in ['Cluster', 'Cluster_Label']]
        f.write('\n'.join(feature_cols))
    print(f"    ✓ Saved cluster features to {feature_cols_path}")
    
    # Clean up temp file
    if temp_processed_path.exists():
        temp_processed_path.unlink()
    
    print("\n" + "=" * 70)
    print("✓ CLUSTERING MODEL TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nTrained with {n_clusters} clusters")
    print(f"Using existing cluster names from models/cluster_names.json")
    
    return clusterer


if __name__ == "__main__":
    train_clustering_model()
