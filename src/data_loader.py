import pandas as pd
import os


class DataLoader:
    """Handles loading data from CSV files."""
    
    def __init__(self, file_path: str):
        """
        Initialize DataLoader with file path.
        
        Args:
            file_path: Path to the CSV file
        """
        self.file_path = file_path
    
    def load(self) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Returns:
            DataFrame containing the loaded data
        
        Raises:
            FileNotFoundError: If the file doesn't exist
            Exception: For other loading errors
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        try:
            # Try different separators as the CSV might use different delimiters
            try:
                df = pd.read_csv(self.file_path, on_bad_lines='skip', engine='python')
            except:
                try:
                    df = pd.read_csv(self.file_path, sep=';', on_bad_lines='skip', engine='python')
                except:
                    df = pd.read_csv(self.file_path, on_bad_lines='skip')
            
            # Clean column names (remove extra spaces and special characters like ;;)
            df.columns = df.columns.str.strip().str.replace(';;', '', regex=False)
            
           
            

                
            
            
            print(f"[OK] Data loaded successfully from {self.file_path}")
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            
            return df
            
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
