import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc, balanced_accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ModelFactory:
    """
    Factory class to create, train, and evaluate multiple classification models.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the model factory.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.class_weight = 'balanced'
    
    def create_models(self):
        """
        Create a dictionary of models with balanced class weights.
        """
        print("=" * 70)
        print("CREATING MODELS")
        print("=" * 70)
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                class_weight=self.class_weight,
                max_iter=1000,
                random_state=self.random_state
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                class_weight=self.class_weight,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=self.random_state
            ),
            'AdaBoost': AdaBoostClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=self.random_state
            ),
            'SVM': SVC(
                class_weight=self.class_weight,
                kernel='rbf',
                probability=True,
                random_state=self.random_state
            )
        }
        
        print(f"\nCreated {len(self.models)} models:")
        for name in self.models.keys():
            print(f"  ✓ {name}")
    
    def train_models(self, X_train, y_train):
        """
        Train all models on training data.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        print("\n" + "=" * 70)
        print("TRAINING MODELS")
        print("=" * 70)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            print(f"  ✓ {name} trained successfully")
        
        print(f"\nAll models trained on {X_train.shape[0]} samples")
    
    def evaluate_models(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """
        Evaluate models on train, validation, and test sets.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            X_test, y_test: Test data
        """
        print("\n" + "=" * 70)
        print("EVALUATING MODELS")
        print("=" * 70)
        
        for name, model in self.models.items():
            print(f"\n{name}:")
            print("-" * 70)
            
            # Predictions on all sets
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)
            y_test_pred = model.predict(X_test)
            
            # Get probabilities for ROC-AUC
            try:
                y_test_proba = model.predict_proba(X_test)
                roc_auc = roc_auc_score(y_test, y_test_proba, multi_class='ovr', zero_division=0)
            except:
                roc_auc = None
            
            # Calculate metrics
            metrics = {
                'Model': name,
                'Train Accuracy': accuracy_score(y_train, y_train_pred),
                'Train Balanced Accuracy': balanced_accuracy_score(y_train, y_train_pred),
                'Val Accuracy': accuracy_score(y_val, y_val_pred),
                'Val Balanced Accuracy': balanced_accuracy_score(y_val, y_val_pred),
                'Test Accuracy': accuracy_score(y_test, y_test_pred),
                'Test Balanced Accuracy': balanced_accuracy_score(y_test, y_test_pred),
                'Test Precision (weighted)': precision_score(y_test, y_test_pred, average='weighted', zero_division=0),
                'Test Recall (weighted)': recall_score(y_test, y_test_pred, average='weighted', zero_division=0),
                'Test F1 (weighted)': f1_score(y_test, y_test_pred, average='weighted', zero_division=0),
                'Test ROC-AUC': roc_auc
            }
            
            self.results[name] = metrics
            
            # Print metrics
            print(f"  Train Accuracy: {metrics['Train Accuracy']:.4f}")
            print(f"  Train Balanced Accuracy: {metrics['Train Balanced Accuracy']:.4f}")
            print(f"  Validation Accuracy: {metrics['Val Accuracy']:.4f}")
            print(f"  Validation Balanced Accuracy: {metrics['Val Balanced Accuracy']:.4f}")
            print(f"  Test Accuracy: {metrics['Test Accuracy']:.4f}")
            print(f"  Test Balanced Accuracy: {metrics['Test Balanced Accuracy']:.4f}")
            print(f"  Test Precision (weighted): {metrics['Test Precision (weighted)']:.4f}")
            print(f"  Test Recall (weighted): {metrics['Test Recall (weighted)']:.4f}")
            print(f"  Test F1 (weighted): {metrics['Test F1 (weighted)']:.4f}")
            if roc_auc is not None:
                print(f"  Test ROC-AUC (OvR): {roc_auc:.4f}")
            
            # Detailed classification report for test set
            print(f"\n  Classification Report (Test Set):")
            print(classification_report(y_test, y_test_pred, zero_division=0))
    
    def get_results_dataframe(self):
        """
        Get results as a pandas DataFrame for easy comparison.
        
        Returns:
            DataFrame with all model results
        """
        return pd.DataFrame(self.results).T
    
    def save_results(self, output_path='model_results.csv'):
        """
        Save model results to CSV.
        
        Args:
            output_path: Path to save results
        """
        results_df = self.get_results_dataframe()
        results_df.to_csv(output_path)
        print(f"\n✓ Results saved to {output_path}")
        return results_df


def main():
    """Main training and evaluation pipeline."""
    
    print("=" * 70)
    print("GAMING STUDY - ANXIETY PREDICTION MODELING")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv('train_data.csv')
    val_df = pd.read_csv('val_data.csv')
    test_df = pd.read_csv('test_data.csv')
    
    print(f"  Train: {train_df.shape}")
    print(f"  Validation: {val_df.shape}")
    print(f"  Test: {test_df.shape}")
    
    # Separate features and target
    X_train = train_df.drop('GAD_T', axis=1)
    y_train = train_df['GAD_T']
    
    X_val = val_df.drop('GAD_T', axis=1)
    y_val = val_df['GAD_T']
    
    X_test = test_df.drop('GAD_T', axis=1)
    y_test = test_df['GAD_T']
    
    print(f"\nFeatures: {X_train.shape[1]}")
    print(f"Classes: {y_train.unique()}")
    print(f"Class distribution (Train):\n{y_train.value_counts()}")
    
    # Create and train models
    factory = ModelFactory(random_state=42)
    factory.create_models()
    factory.train_models(X_train, y_train)
    factory.evaluate_models(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # Save and display results
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    results_df = factory.save_results('model_results.csv')
    print("\nResults Summary:")
    print(results_df)
    
    print("\n" + "=" * 70)
    print("COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
