"""
Data Cleaning and Anonymization Module

This module handles:
- Data cleaning (missing values, outliers)
- Patient name anonymization (Name -> 25XXX format)
- Protocol standardization
- Data validation

Author: Data Science Team
Date: December 2024
"""

import os
import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple


class DataCleaner:
    """
    Clean and preprocess the patient dataset.
    
    Attributes:
        df (pd.DataFrame): The patient dataset
        name_mapping (dict): Mapping of original names to anonymized IDs
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the data cleaner.
        
        Args:
            df: Patient DataFrame to clean
        """
        self.df = df.copy()
        self.name_mapping = {}
        self.protocol_mapping = {}
        
    def anonymize_patient_ids(self, start_id: int = 2500) -> pd.DataFrame:
        """
        Anonymize patient names by converting them to 25XXX format.
        
        Example: Row 32: Foulena K → 25032
        
        Args:
            start_id: Starting ID number (default 2500)
            
        Returns:
            DataFrame with anonymized patient IDs
        """
        print("Anonymizing patient IDs...")
        
        # Create mapping for each unique name
        unique_names = self.df['patient_id'].unique()
        
        for idx, name in enumerate(unique_names):
            # Create ID in format 25XXX where XXX is the index
            anonymized_id = f"25{str(idx + 1).zfill(3)}"
            self.name_mapping[name] = anonymized_id
        
        # Apply mapping
        self.df['patient_id'] = self.df['patient_id'].map(self.name_mapping)
        
        print(f"Anonymized {len(unique_names)} unique patient names")
        return self.df
    
    def standardize_protocols(self) -> pd.DataFrame:
        """
        Standardize protocol names to consistent values:
        - fixed antagonist
        - flexible antagonist
        - agonist
        
        Returns:
            DataFrame with standardized protocol names
        """
        print("Standardizing protocol names...")
        
        def normalize_protocol(protocol: str) -> str:
            if pd.isna(protocol):
                return np.nan
            
            protocol_lower = str(protocol).lower().strip()
            
            # Agonist protocols
            if protocol_lower in ['agonist', 'agoni', 'agon']:
                return 'agonist'
            
            # Fixed antagonist protocols
            elif any(x in protocol_lower for x in ['fixed antag', 'fixed anta', 'fix antag']):
                return 'fixed antagonist'
            
            # Flexible antagonist protocols
            elif any(x in protocol_lower for x in ['flexible antag', 'flex antag', 'flex anta']):
                return 'flexible antagonist'
            
            # Default to flexible antagonist for unrecognized antagonist variants
            elif 'antag' in protocol_lower or 'anta' in protocol_lower:
                return 'flexible antagonist'
            
            return protocol
        
        original_protocols = self.df['Protocol'].unique()
        self.df['Protocol'] = self.df['Protocol'].apply(normalize_protocol)
        new_protocols = self.df['Protocol'].unique()
        
        print(f"Protocols standardized: {list(original_protocols)} -> {list(new_protocols)}")
        return self.df
    
    def handle_missing_values(self, strategy: str = 'median') -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            strategy: Strategy for imputation ('median', 'mean', 'drop')
            
        Returns:
            DataFrame with handled missing values
        """
        print(f"Handling missing values with strategy: {strategy}")
        
        # Identify numeric columns
        numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC', 'cycle_number']
        
        # Report missing values
        missing_report = self.df[numeric_cols].isnull().sum()
        print("Missing values per column:")
        print(missing_report[missing_report > 0])
        
        if strategy == 'median':
            for col in numeric_cols:
                if col in self.df.columns:
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)
                    
        elif strategy == 'mean':
            for col in numeric_cols:
                if col in self.df.columns:
                    mean_val = self.df[col].mean()
                    self.df[col].fillna(mean_val, inplace=True)
                    
        elif strategy == 'drop':
            self.df.dropna(subset=numeric_cols, inplace=True)
        
        # Handle Protocol missing values with mode
        if self.df['Protocol'].isnull().any():
            mode_val = self.df['Protocol'].mode()[0]
            self.df['Protocol'].fillna(mode_val, inplace=True)
        
        print(f"Remaining missing values: {self.df.isnull().sum().sum()}")
        return self.df
    
    def remove_duplicates(self) -> pd.DataFrame:
        """
        Remove duplicate rows from the dataset.
        
        Returns:
            DataFrame with duplicates removed
        """
        initial_count = len(self.df)
        
        # Remove exact duplicates
        self.df.drop_duplicates(inplace=True)
        
        final_count = len(self.df)
        print(f"Removed {initial_count - final_count} duplicate rows")
        
        return self.df
    
    def validate_data(self) -> Dict:
        """
        Validate data quality and return report.
        
        Returns:
            Dictionary containing validation results
        """
        report = {
            'total_rows': len(self.df),
            'missing_values': self.df.isnull().sum().to_dict(),
            'data_types': self.df.dtypes.to_dict(),
            'unique_protocols': list(self.df['Protocol'].unique()),
            'unique_responses': list(self.df['Patient Response'].unique()),
            'age_range': (self.df['Age'].min(), self.df['Age'].max()),
            'amh_range': (self.df['AMH'].min(), self.df['AMH'].max())
        }
        
        # Check for invalid values
        report['invalid_ages'] = len(self.df[(self.df['Age'] < 18) | (self.df['Age'] > 50)])
        report['invalid_amh'] = len(self.df[self.df['AMH'] < 0])
        
        return report
    
    def clean_all(self, imputation_strategy: str = 'median') -> pd.DataFrame:
        """
        Run all cleaning steps.
        
        Args:
            imputation_strategy: Strategy for missing value imputation
            
        Returns:
            Cleaned DataFrame
        """
        print("=" * 50)
        print("Starting data cleaning pipeline")
        print("=" * 50)
        
        # Step 1: Anonymize patient IDs
        self.anonymize_patient_ids()
        
        # Step 2: Standardize protocols
        self.standardize_protocols()
        
        # Step 3: Remove duplicates
        self.remove_duplicates()
        
        # Step 4: Handle missing values
        self.handle_missing_values(strategy=imputation_strategy)
        
        # Step 5: Validate
        report = self.validate_data()
        
        print("=" * 50)
        print("Cleaning complete!")
        print(f"Final dataset shape: {self.df.shape}")
        print(f"Target distribution:\n{self.df['Patient Response'].value_counts()}")
        print("=" * 50)
        
        return self.df
    
    def get_name_mapping(self) -> Dict:
        """
        Get the name to ID mapping for reference.
        
        Returns:
            Dictionary mapping original names to anonymized IDs
        """
        return self.name_mapping
    
    def save_mapping(self, output_path: str) -> None:
        """
        Save the name mapping to a file (for audit purposes).
        
        Args:
            output_path: Path to save the mapping
        """
        mapping_df = pd.DataFrame([
            {'original_name': k, 'anonymized_id': v}
            for k, v in self.name_mapping.items()
        ])
        mapping_df.to_csv(output_path, index=False)
        print(f"Name mapping saved to {output_path}")


def clean_dataset(input_path: str, output_path: str) -> pd.DataFrame:
    """
    Main function to clean the patient dataset.
    
    Args:
        input_path: Path to raw CSV file
        output_path: Path to save cleaned CSV file
        
    Returns:
        Cleaned DataFrame
    """
    # Load data
    print(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows")
    
    # Clean data
    cleaner = DataCleaner(df)
    cleaned_df = cleaner.clean_all()
    
    # Save cleaned data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")
    
    # Save name mapping (for audit)
    mapping_path = output_path.replace('.csv', '_name_mapping.csv')
    cleaner.save_mapping(mapping_path)
    
    return cleaned_df


if __name__ == "__main__":
    import sys
    
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Default paths
    input_path = os.path.join(project_root, 'data', 'raw', 'patients.csv')
    output_path = os.path.join(project_root, 'data', 'processed', 'patients_cleaned.csv')
    
    # Allow command line arguments
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    
    if os.path.exists(input_path):
        cleaned_df = clean_dataset(input_path, output_path)
        print("\nSample of cleaned data:")
        print(cleaned_df.head())
    else:
        print(f"Input file not found: {input_path}")
        print("Please provide a valid path or place patients.csv in data/raw/")
