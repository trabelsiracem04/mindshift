# app/dashboard.py

import pandas as pd
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "GamingStudy_data.csv"

def _get_anxiety_by_hours(df):
    """Calculate average anxiety level for different gaming hour ranges."""
    hours_bins = [0, 10, 20, 30, 40, 50, 100]
    hours_labels = ['0-10h', '10-20h', '20-30h', '30-40h', '40-50h', '50+h']
    df_copy = df.copy()
    df_copy['hours_category'] = pd.cut(df_copy['Hours'], bins=hours_bins, labels=hours_labels, include_lowest=True)
    
    result = df_copy.groupby('hours_category', observed=True)['GAD_T'].mean().round(2).to_dict()
    return {str(k): float(v) for k, v in result.items()}

def _get_anxiety_by_age(df):
    """Calculate average anxiety level for different age groups."""
    age_bins = [0, 18, 25, 30, 35, 100]
    age_labels = ['<18', '18-24', '25-29', '30-34', '35+']
    df_copy = df.copy()
    df_copy['age_category'] = pd.cut(df_copy['Age'], bins=age_bins, labels=age_labels, include_lowest=True)
    
    result = df_copy.groupby('age_category', observed=True)['GAD_T'].mean().round(2).to_dict()
    return {str(k): float(v) for k, v in result.items()}

def _get_anxiety_by_playstyle(df):
    """Calculate average anxiety level for top playstyles."""
    top_playstyles = df['Playstyle'].value_counts().head(5).index
    result = df[df['Playstyle'].isin(top_playstyles)].groupby('Playstyle')['GAD_T'].mean().round(2).to_dict()
    return {str(k): float(v) for k, v in result.items()}

def get_dataset_statistics():
    """
    Calculate key statistics from the dataset.
    
    Returns:
        Dictionary with dataset statistics
    """
    try:
        # Load dataset
        df = pd.read_csv(DATA_PATH)
        
        # Gaming hours bins for distribution
        hours_bins = [0, 10, 20, 30, 40, 50, 100]
        hours_labels = ['0-10h', '10-20h', '20-30h', '30-40h', '40-50h', '50+h']
        df['hours_category'] = pd.cut(df['Hours'], bins=hours_bins, labels=hours_labels, include_lowest=True)
        
        # Age bins for distribution
        age_bins = [0, 18, 25, 30, 35, 100]
        age_labels = ['<18', '18-24', '25-29', '30-34', '35+']
        df['age_category'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, include_lowest=True)
        
        stats = {
            "total_participants": len(df),
            "demographics": {
                "avg_age": round(df['Age'].mean(), 1),
                "age_range": f"{df['Age'].min()}-{df['Age'].max()}",
                "gender_distribution": df['Gender'].value_counts().to_dict(),
                "age_distribution": df['age_category'].value_counts().sort_index().to_dict(),
            },
            "gaming_behavior": {
                "avg_hours_per_week": round(df['Hours'].mean(), 1),
                "max_hours": int(df['Hours'].max()),
                "min_hours": int(df['Hours'].min()),
                "hours_distribution": df['hours_category'].value_counts().sort_index().to_dict(),
                "platform_distribution": df['Platform'].value_counts().to_dict(),
                "playstyle_distribution": df['Playstyle'].value_counts().head(5).to_dict(),
                "avg_streams": round(df['streams'].mean(), 1),
                "streamers_percentage": round((df['streams'] > 0).sum() / len(df) * 100, 1),
            },
            "anxiety_distribution": {
                "low": int(((df['GAD_T'] <= 4).sum() / len(df)) * 100),
                "moderate": int((((df['GAD_T'] > 4) & (df['GAD_T'] <= 9)).sum() / len(df)) * 100),
                "high": int(((df['GAD_T'] > 9).sum() / len(df)) * 100),
            },
            "anxiety_analysis": {
                "anxiety_by_hours": _get_anxiety_by_hours(df),
                "anxiety_by_age": _get_anxiety_by_age(df),
                "anxiety_by_playstyle": _get_anxiety_by_playstyle(df),
                "avg_anxiety_score": round(df['GAD_T'].mean(), 2),
                "anxiety_score_range": f"{df['GAD_T'].min()}-{df['GAD_T'].max()}",
            },
            "key_insights": {
                "high_anxiety_gamers": int((df['GAD_T'] > 9).sum()),
                "heavy_gamers": int((df['Hours'] > 35).sum()),
                "social_gamers": int(df['Playstyle'].str.contains('Multiplayer', na=False).sum()),
                "top_game": df['Game'].value_counts().index[0] if 'Game' in df.columns and len(df['Game'].value_counts()) > 0 else "N/A",
            }
        }
        
        return stats
    except Exception as e:
        return {"error": f"Could not load statistics: {str(e)}"}


def get_correlation_data():
    """
    Calculate correlations between key variables.
    
    Returns:
        Dictionary with correlation data
    """
    try:
        df = pd.read_csv(DATA_PATH)
        
        # Select numeric columns for correlation
        numeric_cols = ['Hours', 'Age', 'GAD_T', 'SPIN_T', 'SWL_T', 'streams', 'Narcissism']
        correlation_matrix = df[numeric_cols].corr()
        
        # Convert to format suitable for heatmap
        correlations = []
        for i, row in enumerate(numeric_cols):
            for j, col in enumerate(numeric_cols):
                correlations.append({
                    "x": row,
                    "y": col,
                    "value": round(correlation_matrix.iloc[i, j], 3)
                })
        
        return {
            "variables": numeric_cols,
            "correlations": correlations
        }
    except Exception as e:
        return {"error": f"Could not calculate correlations: {str(e)}"}


def get_cluster_statistics():
    """
    Get statistics about trained clusters if available.
    
    Returns:
        Dictionary with cluster information
    """
    try:
        import joblib
        
        cluster_model_path = PROJECT_ROOT / "models" / "cluster_model.pkl"
        cluster_names_path = PROJECT_ROOT / "models" / "cluster_names.json"
        
        if not cluster_model_path.exists() or not cluster_names_path.exists():
            return {"error": "Cluster models not found. Please train models first."}
        
        # Load cluster names
        with open(cluster_names_path, 'r') as f:
            cluster_names = json.load(f)
        
        # Load cluster model to get number of clusters
        cluster_model = joblib.load(cluster_model_path)
        n_clusters = cluster_model.n_clusters
        
        return {
            "n_clusters": n_clusters,
            "cluster_info": cluster_names
        }
    except Exception as e:
        return {"error": f"Could not load cluster info: {str(e)}"}


def get_model_performance():
    """
    Get model performance metrics if available.
    
    Returns:
        Dictionary with model metrics
    """
    try:
        metadata_path = PROJECT_ROOT / "models" / "anxiety_model_metadata.json"
        
        if not metadata_path.exists():
            return {"error": "Model metadata not found. Please train models first."}
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return metadata
    except Exception as e:
        return {"error": f"Could not load model metadata: {str(e)}"}
