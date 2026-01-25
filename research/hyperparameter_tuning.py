import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, balanced_accuracy_score
)
import warnings
import os
import sys
from joblib import dump, load

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class HyperparameterTuner:
    """
    Perform hyperparameter tuning on classification models.
    """
    
    def __init__(self, random_state=42, cv=3):
        """
        Initialize the tuner.
        
        Args:
            random_state: Random seed for reproducibility
            cv: Number of cross-validation folds
        """
        self.random_state = random_state
        self.cv = cv
        self.tuned_models = {}
        self.tuning_results = {}
    
    def tune_gradient_boosting(self, X_train, y_train):
        """
        Tune Gradient Boosting hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        print("\n" + "=" * 70)
        print("TUNING: GRADIENT BOOSTING")
        print("=" * 70)
        
        param_grid = {
            'n_estimators': [150, 250, 350],
            'learning_rate': [0.01, 0.05, 0.15],
            'max_depth': [4, 6, 8],
            'min_samples_split': [2, 8],
            'subsample': [0.7, 0.95]
        }
        
        base_model = GradientBoostingClassifier(random_state=self.random_state)
        
        print(f"\nPerforming GridSearchCV with {self.cv}-fold cross-validation...")
        print(f"Total combinations to test: {np.prod([len(v) for v in param_grid.values()])}")
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=self.cv,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\nBest parameters found:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"Best CV F1-Score: {grid_search.best_score_:.4f}")
        
        self.tuned_models['Gradient Boosting'] = grid_search.best_estimator_
        self.tuning_results['Gradient Boosting'] = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
        return grid_search.best_estimator_
    
    def tune_random_forest(self, X_train, y_train):
        """
        Tune Random Forest hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        print("\n" + "=" * 70)
        print("TUNING: RANDOM FOREST")
        print("=" * 70)
        
        param_dist = {
            'n_estimators': [150, 250],
            'max_depth': [20, 30, None],
            'min_samples_split': [2, 4, 8],
            'max_features': ['sqrt', 'log2', None]
        }
        
        base_model = RandomForestClassifier(
            class_weight='balanced',
            random_state=self.random_state,
            n_jobs=-1
        )
        
        print(f"\nPerforming RandomizedSearchCV with {self.cv}-fold cross-validation...")
        print(f"Testing 12 random parameter combinations...")
        
        random_search = RandomizedSearchCV(
            base_model,
            param_dist,
            n_iter=12,
            cv=self.cv,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=0,
            random_state=self.random_state
        )
        
        random_search.fit(X_train, y_train)
        
        print(f"\nBest parameters found:")
        for param, value in random_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"Best CV F1-Score: {random_search.best_score_:.4f}")
        
        self.tuned_models['Random Forest'] = random_search.best_estimator_
        self.tuning_results['Random Forest'] = {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'cv_results': random_search.cv_results_
        }
        
        return random_search.best_estimator_
    
    def tune_logistic_regression(self, X_train, y_train):
        """
        Tune Logistic Regression hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        print("\n" + "=" * 70)
        print("TUNING: LOGISTIC REGRESSION")
        print("=" * 70)
        
        param_grid = {
            'C': [0.01, 0.1, 1, 5, 50],
            'solver': ['lbfgs', 'saga'],
            'max_iter': [2000, 3000]
        }
        
        base_model = LogisticRegression(
            class_weight='balanced',
            random_state=self.random_state
        )
        
        print(f"\nPerforming GridSearchCV with {self.cv}-fold cross-validation...")
        print(f"Total combinations to test: {np.prod([len(v) for v in param_grid.values()])}")
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=self.cv,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\nBest parameters found:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"Best CV F1-Score: {grid_search.best_score_:.4f}")
        
        self.tuned_models['Logistic Regression'] = grid_search.best_estimator_
        self.tuning_results['Logistic Regression'] = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
        return grid_search.best_estimator_
    
    def evaluate_tuned_models(self, X_val, y_val, X_test, y_test):
        """
        Evaluate all tuned models on validation and test sets.
        
        Args:
            X_val, y_val: Validation data
            X_test, y_test: Test data
        """
        print("\n" + "=" * 70)
        print("EVALUATING TUNED MODELS")
        print("=" * 70)
        
        results = []
        
        for name, model in self.tuned_models.items():
            print(f"\n{name}:")
            print("-" * 70)
            
            # Predictions
            y_val_pred = model.predict(X_val)
            y_test_pred = model.predict(X_test)
            
            # Metrics
            val_acc = accuracy_score(y_val, y_val_pred)
            val_balanced_acc = balanced_accuracy_score(y_val, y_val_pred)
            test_acc = accuracy_score(y_test, y_test_pred)
            test_balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
            test_precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
            test_recall = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
            test_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
            
            print(f"  Validation Accuracy: {val_acc:.4f}")
            print(f"  Validation Balanced Accuracy: {val_balanced_acc:.4f}")
            print(f"  Test Accuracy: {test_acc:.4f}")
            print(f"  Test Balanced Accuracy: {test_balanced_acc:.4f}")
            print(f"  Test Precision (weighted): {test_precision:.4f}")
            print(f"  Test Recall (weighted): {test_recall:.4f}")
            print(f"  Test F1 (weighted): {test_f1:.4f}")
            
            print(f"\n  Classification Report (Test Set):")
            print(classification_report(y_test, y_test_pred, zero_division=0))
            
            results.append({
                'Model': name,
                'CV F1-Score': self.tuning_results[name]['best_score'],
                'Val Accuracy': val_acc,
                'Val Balanced Accuracy': val_balanced_acc,
                'Test Accuracy': test_acc,
                'Test Balanced Accuracy': test_balanced_acc,
                'Test Precision': test_precision,
                'Test Recall': test_recall,
                'Test F1': test_f1
            })
        
        return pd.DataFrame(results)
    
    def save_results(self, results_df, output_path='tuned_model_results.csv'):
        """
        Save tuning results to CSV.
        
        Args:
            results_df: Results DataFrame
            output_path: Path to save
        """
        results_df.to_csv(output_path, index=False)
        print(f"\n✓ Tuned model results saved to {output_path}")
    
    def save_models(self, model_dir='tuned_models'):
        """
        Save tuned models to disk.
        
        Args:
            model_dir: Directory to save models
        """
        os.makedirs(model_dir, exist_ok=True)
        
        print(f"\nSaving tuned models to {model_dir}/...")
        for name, model in self.tuned_models.items():
            filepath = os.path.join(model_dir, f'{name.replace(" ", "_")}.pkl')
            dump(model, filepath)
            print(f"  ✓ {name} saved")


def main():
    """Main hyperparameter tuning pipeline."""
    
    print("=" * 70)
    print("HYPERPARAMETER TUNING FOR ANXIETY PREDICTION MODELS")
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
    
    # Initialize tuner
    tuner = HyperparameterTuner(random_state=42, cv=5)
    
    # Tune models
    tuner.tune_gradient_boosting(X_train, y_train)
    tuner.tune_random_forest(X_train, y_train)
    tuner.tune_logistic_regression(X_train, y_train)
    
    # Evaluate tuned models
    results_df = tuner.evaluate_tuned_models(X_val, y_val, X_test, y_test)
    
    # Save results
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    tuner.save_results(results_df)
    tuner.save_models()
    
    print("\nTuned Model Comparison:")
    print(results_df.to_string(index=False))
    
    # Find best model
    best_model = results_df.loc[results_df['Test F1'].idxmax()]
    print(f"\n🏆 Best Tuned Model: {best_model['Model']}")
    print(f"   Test Accuracy: {best_model['Test Accuracy']:.4f}")
    print(f"   Test F1-Score: {best_model['Test F1']:.4f}")
    
    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
