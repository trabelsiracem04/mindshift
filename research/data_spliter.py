import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DataSplitter:
    """
    Split data into train, validation, and test sets with balanced classes.
    Also handles feature scaling.
    """
    
    def __init__(self, test_size=0.2, val_size=0.2, random_state=42):
        """
        Initialize the data splitter.
        
        Args:
            test_size: Fraction of data for test set (default 0.2)
            val_size: Fraction of remaining data for validation set (default 0.2)
            random_state: Random seed for reproducibility
        """
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.numerical_cols = None
        self.scaler_fitted = False
    
    def split_data(self, df, target_col='GAD_T', train_size=None):
        """
        Split data into train, validation, and test sets with stratification.
        
        Args:
            df: DataFrame to split
            target_col: Name of target column for stratification
            train_size: Size of training set (remaining after test split)
        
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        print("=" * 70)
        print("DATA SPLITTING")
        print("=" * 70)
        
        print(f"\nOriginal data shape: {df.shape}")
        print(f"Target variable: {target_col}")
        print(f"Target distribution:\n{df[target_col].value_counts()}")
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # First split: separate test set (stratified)
        print(f"\n1. Splitting test set ({self.test_size*100}%)...")
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            stratify=y,
            random_state=self.random_state
        )
        
        # Second split: separate validation from train (stratified)
        print(f"2. Splitting validation set ({self.val_size*100}% of remaining)...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=self.val_size,
            stratify=y_temp,
            random_state=self.random_state
        )
        
        # Print split results
        print(f"\nSplit Results:")
        print(f"  Train set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
        print(f"    Target distribution: {dict(y_train.value_counts())}")
        print(f"\n  Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(df)*100:.1f}%)")
        print(f"    Target distribution: {dict(y_val.value_counts())}")
        print(f"\n  Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
        print(f"    Target distribution: {dict(y_test.value_counts())}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def fit_scaler(self, X_train):
        """
        Fit the scaler on training data.
        
        Args:
            X_train: Training features
        """
        print("\n" + "=" * 70)
        print("FEATURE SCALING")
        print("=" * 70)
        
        # Identify numerical columns
        self.numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"\nIdentified {len(self.numerical_cols)} numerical columns:")
        print(f"  {self.numerical_cols}")
        
        # Fit scaler on training data
        print(f"\nFitting StandardScaler on training data...")
        self.scaler.fit(X_train[self.numerical_cols])
        self.scaler_fitted = True
        
        print(f"Scaler fitted successfully")
        print(f"  Mean: {self.scaler.mean_}")
        print(f"  Std Dev: {self.scaler.scale_}")
    
    def scale_data(self, X_train, X_val, X_test):
        """
        Scale features using fitted scaler.
        
        Args:
            X_train: Training features
            X_val: Validation features
            X_test: Test features
        
        Returns:
            Tuple of (X_train_scaled, X_val_scaled, X_test_scaled)
        """
        if not self.scaler_fitted:
            raise ValueError("Scaler must be fitted first using fit_scaler()")
        
        print(f"\nScaling features...")
        
        # Scale all sets using the fitted scaler
        X_train_scaled = X_train.copy()
        X_val_scaled = X_val.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[self.numerical_cols] = self.scaler.transform(X_train[self.numerical_cols])
        X_val_scaled[self.numerical_cols] = self.scaler.transform(X_val[self.numerical_cols])
        X_test_scaled[self.numerical_cols] = self.scaler.transform(X_test[self.numerical_cols])
        
        print(f"Scaling completed")
        print(f"  Train set - Mean: {X_train_scaled[self.numerical_cols].mean().mean():.6f}, "
              f"Std: {X_train_scaled[self.numerical_cols].std().mean():.6f}")
        print(f"  Val set - Mean: {X_val_scaled[self.numerical_cols].mean().mean():.6f}, "
              f"Std: {X_val_scaled[self.numerical_cols].std().mean():.6f}")
        print(f"  Test set - Mean: {X_test_scaled[self.numerical_cols].mean().mean():.6f}, "
              f"Std: {X_test_scaled[self.numerical_cols].std().mean():.6f}")
        
        return X_train_scaled, X_val_scaled, X_test_scaled


if __name__ == "__main__":
    # Load processed data
    data_path = 'processed_data.csv'
    
    print("Loading processed data...")
    print(f"Data path: {os.path.abspath(data_path)}")
    
    df = pd.read_csv(data_path)
    print(f"Data loaded: {df.shape}")
    
    # Initialize splitter
    splitter = DataSplitter(test_size=0.2, val_size=0.2, random_state=42)
    
    # Split data with stratification
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.split_data(
        df, 
        target_col='GAD_T'
    )
    
    # Fit scaler on training data
    splitter.fit_scaler(X_train)
    
    # Scale all sets
    X_train_scaled, X_val_scaled, X_test_scaled = splitter.scale_data(
        X_train, X_val, X_test
    )
    
    # Save splits
    print("\n" + "=" * 70)
    print("SAVING SPLITS")
    print("=" * 70)
    
    # Save training set
    train_df = pd.concat([X_train_scaled, y_train], axis=1)
    train_df.to_csv('train_data.csv', index=False)
    print(f"\n✓ Training data saved: train_data.csv ({train_df.shape})")
    
    # Save validation set
    val_df = pd.concat([X_val_scaled, y_val], axis=1)
    val_df.to_csv('val_data.csv', index=False)
    print(f"✓ Validation data saved: val_data.csv ({val_df.shape})")
    
    # Save test set
    test_df = pd.concat([X_test_scaled, y_test], axis=1)
    test_df.to_csv('test_data.csv', index=False)
    print(f"✓ Test data saved: test_data.csv ({test_df.shape})")
    
    print("\n" + "=" * 70)
