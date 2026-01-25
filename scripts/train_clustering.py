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
    n_clusters = 4  # Based on your cluster_names.json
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
    
    # Create cluster names mapping with detailed descriptions
    cluster_names_mapping = {}
    for cluster_id in sorted(clusterer.df_selected['Cluster'].unique()):
        cluster_data = clusterer.df_selected[clusterer.df_selected['Cluster'] == cluster_id]
        
        # Get characteristics
        avg_hours = cluster_data['Hours'].mean() if 'Hours' in cluster_data.columns else 0
        
        # Determine playstyle (most common)
        playstyle_cols = [col for col in cluster_data.columns if col.startswith('Playstyle_')]
        playstyle = "Mixed"
        if playstyle_cols:
            max_col = max(playstyle_cols, key=lambda col: cluster_data[col].sum())
            playstyle = max_col.replace('Playstyle_', '')
        
        # Create descriptive labels based on analysis
        if avg_hours > 25:
            if 'Solo' in playstyle or 'Singleplayer' in playstyle:
                name = "Solo Night Grinders"
                description = "Players who spend long hours gaming alone with limited social interaction."
            else:
                name = "Competitive High-Engagers"
                description = "Highly engaged players focused on competitive gaming experiences."
        elif avg_hours > 15:
            name = "Social Co-op Balancers"
            description = "Gamers who balance playtime with social interaction and collaborative play."
        else:
            name = "Casual Relaxed Players"
            description = "Light, casual gamers who play occasionally and show balanced life satisfaction."
        
        cluster_names_mapping[str(cluster_id)] = {
            "name": name,
            "description": description
        }
    
    # Save cluster names
    cluster_names_path = MODELS_DIR / "cluster_names.json"
    with open(cluster_names_path, 'w', encoding='utf-8') as f:
        json.dump(cluster_names_mapping, f, indent=2, ensure_ascii=False)
    print(f"    ✓ Saved cluster names to {cluster_names_path}")
    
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
    print(f"\nCluster Profiles:")
    for cluster_id, info in cluster_names_mapping.items():
        print(f"  Cluster {cluster_id}: {info['name']}")
        print(f"    → {info['description']}")
    
    return clusterer


if __name__ == "__main__":
    train_clustering_model()
