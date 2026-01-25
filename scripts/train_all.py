import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_anxiety import train_anxiety_model
from scripts.train_clustering import train_clustering_model

def main():
    """Train all models."""
    print("\n" + "=" * 70)
    print("TRAINING ALL MODELS")
    print("=" * 70 + "\n")
    
    # Train anxiety model
    print("\nStep 1: Training Anxiety Classification Model")
    print("-" * 70)
    try:
        train_anxiety_model()
        print("✓ Anxiety model training completed\n")
    except Exception as e:
        print(f"✗ Error training anxiety model: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Train clustering model
    print("\nStep 2: Training Clustering Model")
    print("-" * 70)
    try:
        train_clustering_model()
        print("✓ Clustering model training completed\n")
    except Exception as e:
        print(f"✗ Error training clustering model: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 70)
    print("✓ ALL MODELS TRAINED SUCCESSFULLY")
    print("=" * 70)
    print("\nYou can now run the Flask app with: python run.py")
    
    return True


if __name__ == "__main__":
    main()
