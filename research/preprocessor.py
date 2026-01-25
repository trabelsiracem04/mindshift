import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DataPreprocessor:
    """Simplified data preprocessing for gaming study data."""
    
    def __init__(self):
        pass
    
    def categorize_gad_t(self, value):
        """
        Categorize GAD-7 total score into LOW, MID, or HIGH.
        
        GAD-7 scoring:
        - 0-4: Minimal anxiety (LOW)
        - 5-9: Mild anxiety (MID)
        - 10-27: Moderate to Severe anxiety (HIGH)
        """
        if pd.isna(value):
            return None
        
        if value <= 4:
            return 'LOW'
        elif value <= 9:
            return 'MID'
        else:
            return 'HIGH'
    
    def filter_platform(self, df):
        """
        Remove Console and Smartphone/Tablet from Platform column.
        """
        original_count = len(df)
        
        # Remove Console and Smartphone/Tablet entries
        df = df[~df['Platform'].str.contains('Console|Smartphone|Tablet', case=False, na=False)]
        
        removed_count = original_count - len(df)
        print(f"  Removed {removed_count} rows with Console/Smartphone/Tablet platform")
        print(f"  Remaining platforms: {df['Platform'].unique().tolist()}")
        
        return df
    
    def filter_whyplay_earnings(self, df):
        """
        Filter whyplay, earnings, Playstyle, and Gender columns to keep only specific classes.
        
        whyplay: Keep only 'having fun', 'improving', 'winning', 'relaxing'
        earnings: Keep only 'i play for fun' and 'I play mostly for fun but earn a little on the side (tournament winnings, streaming, etc)'
        Playstyle: Keep only 'Multiplayer - online - with real life friends', 'Multiplayer - online - with strangers',
                   'Multiplayer - online - with online acquaintances or teammates', 'Singleplayer'
        Gender: Remove 'Other'
        
        Returns:
            DataFrame with filtered classes
        """
        print(f"\n  Filtering whyplay, earnings, Playstyle, and Gender columns...")
        
        initial_count = len(df)
        
        # Define valid classes
        valid_whyplay = ['having fun', 'improving', 'winning', 'relaxing']
        valid_earnings = ['I play for fun', 'I play mostly for fun but earn a little on the side (tournament winnings, streaming, etc)']
        valid_playstyle = [
            'Multiplayer - online - with real life friends',
            'Multiplayer - online - with strangers',
            'Multiplayer - online - with online acquaintances or teammates',
            'Singleplayer'
        ]
        
        # Filter whyplay
        if 'whyplay' in df.columns:
            before = len(df)
            df = df[df['whyplay'].isin(valid_whyplay)]
            after = len(df)
            removed = before - after
            print(f"\n    'whyplay' - Kept classes: {valid_whyplay}")
            print(f"    Removed {removed} rows from 'whyplay'")
        
        # Filter earnings
        if 'earnings' in df.columns:
            before = len(df)
            df = df[df['earnings'].isin(valid_earnings)]
            after = len(df)
            removed = before - after
            print(f"\n    'earnings' - Kept classes: {valid_earnings}")
            print(f"    Removed {removed} rows from 'earnings'")
        
        # Filter Playstyle
        if 'Playstyle' in df.columns:
            before = len(df)
            df = df[df['Playstyle'].isin(valid_playstyle)]
            after = len(df)
            removed = before - after
            print(f"\n    'Playstyle' - Kept classes:")
            for ps in valid_playstyle:
                print(f"      - {ps}")
            print(f"    Removed {removed} rows from 'Playstyle'")
        
        # Filter Gender (remove 'Other')
        if 'Gender' in df.columns:
            before = len(df)
            df = df[df['Gender'] != 'Other']
            after = len(df)
            removed = before - after
            print(f"\n    'Gender' - Removed 'Other' gender")
            print(f"    Removed {removed} rows from 'Gender'")
        
        total_removed = initial_count - len(df)
        print(f"\n  Total rows after filtering: {len(df)}")
        print(f"  Total rows removed: {total_removed}")
        return df
    
    def map_playstyle_to_multiplayer(self, df):
        """
        Map all Playstyle classes containing 'Multiplayer' to a single 'Multiplayer' class.
        Keep 'Singleplayer' as is.
        
        Returns:
            DataFrame with consolidated Playstyle column
        """
        if 'Playstyle' in df.columns:
            print(f"\n  Mapping Playstyle classes containing 'Multiplayer' to 'Multiplayer'...")
            
            # Map all multiplayer variants to 'Multiplayer'
            df['Playstyle'] = df['Playstyle'].apply(
                lambda x: 'Multiplayer' if 'Multiplayer' in x else x
            )
            
            print(f"    Playstyle distribution after mapping:")
            print(f"    {df['Playstyle'].value_counts().to_dict()}")
        
        return df
        
    
    def select_columns(self, df):
        """
        Keep only specified columns.
        """
        required_columns = ['Hours', 'earnings', 'whyplay', 'streams', 'Narcissism', 
                          'Age', 'Work', 'Degree', 'Playstyle', 'Gender', 'SWL_T', 'SPIN_T', 'GAD_T']
        
        # Check which columns exist
        existing_cols = [col for col in required_columns if col in df.columns]
        missing_cols = [col for col in required_columns if col not in df.columns]
        
        if missing_cols:
            print(f"  Warning: Missing columns: {missing_cols}")
        
        df = df[existing_cols]
        print(f"  Selected {len(existing_cols)} columns")
        
        return df
    
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset.
        """
        print("\n  Checking missing values:")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"  Found missing values:")
            print(missing[missing > 0])
            
            # Fill numerical missing values with median
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if df[col].isnull().sum() > 0:
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"    Filled '{col}' with median: {median_val:.2f}")
            
            # Fill categorical missing values with mode
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if df[col].isnull().sum() > 0:
                    mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
                    df[col].fillna(mode_val, inplace=True)
                    print(f"    Filled '{col}' with mode: {mode_val}")
        else:
            print("  No missing values found")
        
        return df
    
    def encode_categorical(self, df):
        """
        One-hot encode categorical variables (except GAD_T which is the target).
        """
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove GAD_T from encoding (it's the target)
        if 'GAD_T' in categorical_cols:
            categorical_cols.remove('GAD_T')
        
        for col in categorical_cols:
            df = pd.get_dummies(df, columns=[col], drop_first=True, prefix=col)
            print(f"  One-hot encoded '{col}'")
        
        return df
    
    def scale_numerical_features(self, df, fit=True):
        """
        Skip scaling - return DataFrame as is.
        """
        print(f"  Skipping scaling of numerical features")
        return df
    
    def fit_transform(self, df):
        """
        Preprocess the data (fit and transform in one step).
        """
        print("=" * 70)
        print("PREPROCESSING DATA")
        print("=" * 70)
        
        print(f"\n1. Initial shape: {df.shape}")
        
        # Step 1: Map GAD_T to categories
        print("\n2. Mapping GAD_T to LOW/MID/HIGH...")
        if 'GAD_T' in df.columns:
            df['GAD_T'] = df['GAD_T'].apply(self.categorize_gad_t)
            print(f"   Distribution:\n{df['GAD_T'].value_counts()}")
        
        # Step 2: Filter Platform
        print("\n3. Filtering Platform column...")
        if 'Platform' in df.columns:
            df = self.filter_platform(df)
            print(f"   Shape after platform filtering: {df.shape}")
        
        # Step 3: Select columns
        print("\n4. Selecting required columns...")
        df = self.select_columns(df)
        print(f"   Shape after column selection: {df.shape}")
        
        # Step 4: Filter earnings and whyplay to keep only specific classes
        print("\n5. Filtering earnings and whyplay columns...")
        df = self.filter_whyplay_earnings(df)
        print(f"   Shape after filtering: {df.shape}")
        
        # Step 5: Map Playstyle multiplayer variants to single 'Multiplayer' class
        print("\n6. Mapping Playstyle classes...")
        df = self.map_playstyle_to_multiplayer(df)
        print(f"   Shape after mapping: {df.shape}")
        
        # Step 6: Handle missing values
        print("\n7. Handling missing values...")
        df = self.handle_missing_values(df)
        
        # Step 7: Encode categorical variables
        print("\n8. Encoding categorical variables...")
        df = self.encode_categorical(df)
        print(f"   Shape after encoding: {df.shape}")
        
        print(f"\nFinal data shape: {df.shape}")
        print(f"Columns: {list(df.columns[:15])}...")
        
        return df


