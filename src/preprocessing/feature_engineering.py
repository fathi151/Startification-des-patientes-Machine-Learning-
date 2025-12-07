"""
Feature Engineering Module

This module handles:
- Feature scaling and normalization
- Feature encoding (categorical to numerical)
- Feature creation and transformation
- Data preparation for ML models

Author: Data Science Team
Date: December 2024
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Dict, Tuple, Optional
import joblib


class FeatureEngineer:
    """
    Feature engineering for the patient dataset.
    
    Attributes:
        df (pd.DataFrame): The patient dataset
        scaler: Fitted scaler object
        label_encoder: Fitted label encoder for target
        protocol_encoder: Fitted encoder for protocol
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the feature engineer.
        
        Args:
            df: Patient DataFrame
        """
        self.df = df.copy()
        self.scaler = None
        self.label_encoder = LabelEncoder()
        self.protocol_mapping = {
            'fixed antagonist': 0,
            'flexible antagonist': 1,
            'agonist': 2
        }
        self.target_mapping = {
            'low': 0,
            'optimal': 1,
            'high': 2
        }
        self.feature_columns = []
        
    def encode_protocol(self) -> pd.DataFrame:
        """
        Encode the Protocol column using one-hot encoding.
        
        Returns:
            DataFrame with encoded protocol
        """
        print("Encoding Protocol column...")
        
        # One-hot encode protocol
        protocol_dummies = pd.get_dummies(
            self.df['Protocol'], 
            prefix='protocol',
            drop_first=False
        )
        
        # Add to dataframe
        self.df = pd.concat([self.df, protocol_dummies], axis=1)
        
        # Drop original column
        self.df.drop('Protocol', axis=1, inplace=True)
        
        print(f"Created columns: {list(protocol_dummies.columns)}")
        return self.df
    
    def encode_target(self) -> pd.DataFrame:
        """
        Encode the target column (Patient Response).
        
        Returns:
            DataFrame with encoded target
        """
        print("Encoding target column...")
        
        # Map target values
        self.df['target'] = self.df['Patient Response'].map(self.target_mapping)
        
        print(f"Target mapping: {self.target_mapping}")
        return self.df
    
    def create_features(self) -> pd.DataFrame:
        """
        Create additional features that may be clinically relevant.
        
        Returns:
            DataFrame with new features
        """
        print("Creating additional features...")
        
        # AMH to AFC ratio (ovarian reserve indicator)
        if 'AMH' in self.df.columns and 'AFC' in self.df.columns:
            self.df['amh_afc_ratio'] = self.df['AMH'] / (self.df['AFC'] + 0.1)
        
        # Age groups (clinical categories)
        if 'Age' in self.df.columns:
            self.df['age_group'] = pd.cut(
                self.df['Age'],
                bins=[0, 30, 35, 40, 50],
                labels=['<30', '30-35', '35-40', '>40']
            )
            # One-hot encode age groups
            age_dummies = pd.get_dummies(self.df['age_group'], prefix='age_group')
            self.df = pd.concat([self.df, age_dummies], axis=1)
            self.df.drop('age_group', axis=1, inplace=True)
        
        # E2 per follicle (response quality indicator)
        if 'E2_day5' in self.df.columns and 'n_Follicles' in self.df.columns:
            self.df['e2_per_follicle'] = self.df['E2_day5'] / (self.df['n_Follicles'] + 0.1)
        
        # Is first cycle (binary feature)
        if 'cycle_number' in self.df.columns:
            self.df['is_first_cycle'] = (self.df['cycle_number'] == 1).astype(int)
        
        print("Additional features created")
        return self.df
    
    def scale_features(self, method: str = 'standard') -> Tuple[pd.DataFrame, object]:
        """
        Scale numerical features.
        
        Args:
            method: Scaling method ('standard', 'minmax')
            
        Returns:
            Tuple of scaled DataFrame and fitted scaler
        """
        print(f"Scaling features with {method} scaler...")
        
        # Identify numerical columns to scale
        numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC', 'cycle_number']
        numeric_cols = [col for col in numeric_cols if col in self.df.columns]
        
        # Add created features
        additional_numeric = ['amh_afc_ratio', 'e2_per_follicle']
        numeric_cols.extend([col for col in additional_numeric if col in self.df.columns])
        
        if method == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()
        
        # Fit and transform
        self.df[numeric_cols] = self.scaler.fit_transform(self.df[numeric_cols])
        
        print(f"Scaled columns: {numeric_cols}")
        return self.df, self.scaler
    
    def prepare_for_modeling(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare final features and target for modeling.
        
        Returns:
            Tuple of features DataFrame and target Series
        """
        # Define feature columns (exclude target and non-feature columns)
        exclude_cols = ['patient_id', 'Patient Response', 'target']
        self.feature_columns = [col for col in self.df.columns if col not in exclude_cols]
        
        X = self.df[self.feature_columns]
        y = self.df['target']
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Feature columns: {self.feature_columns}")
        
        return X, y
    
    def process_all(self, scale: bool = True, create_additional: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Run complete feature engineering pipeline.
        
        Args:
            scale: Whether to scale features
            create_additional: Whether to create additional features
            
        Returns:
            Tuple of features DataFrame and target Series
        """
        print("=" * 50)
        print("Starting feature engineering pipeline")
        print("=" * 50)
        
        # Step 1: Encode target
        self.encode_target()
        
        # Step 2: Encode protocol
        self.encode_protocol()
        
        # Step 3: Create additional features (optional)
        if create_additional:
            self.create_features()
        
        # Step 4: Scale features (optional)
        if scale:
            self.scale_features()
        
        # Step 5: Prepare for modeling
        X, y = self.prepare_for_modeling()
        
        print("=" * 50)
        print("Feature engineering complete!")
        print("=" * 50)
        
        return X, y
    
    def get_feature_names(self) -> list:
        """
        Get list of feature column names.
        
        Returns:
            List of feature names
        """
        return self.feature_columns
    
    def save_artifacts(self, output_dir: str) -> None:
        """
        Save feature engineering artifacts (scaler, encoders).
        
        Args:
            output_dir: Directory to save artifacts
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if self.scaler:
            joblib.dump(self.scaler, os.path.join(output_dir, 'scaler.joblib'))
        
        # Save mappings
        mappings = {
            'protocol_mapping': self.protocol_mapping,
            'target_mapping': self.target_mapping,
            'feature_columns': self.feature_columns
        }
        joblib.dump(mappings, os.path.join(output_dir, 'feature_mappings.joblib'))
        
        print(f"Artifacts saved to {output_dir}")


def prepare_dataset(input_path: str, output_dir: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Main function to prepare the dataset for modeling.
    
    Args:
        input_path: Path to cleaned CSV file
        output_dir: Directory to save processed data and artifacts
        
    Returns:
        Tuple of features DataFrame and target Series
    """
    # Load data
    print(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows")
    
    # Feature engineering
    engineer = FeatureEngineer(df)
    X, y = engineer.process_all()
    
    # Save processed data
    os.makedirs(output_dir, exist_ok=True)
    X.to_csv(os.path.join(output_dir, 'features.csv'), index=False)
    y.to_csv(os.path.join(output_dir, 'target.csv'), index=False)
    
    # Save artifacts
    engineer.save_artifacts(output_dir)
    
    print(f"Processed data saved to {output_dir}")
    
    return X, y


if __name__ == "__main__":
    import sys
    
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Default paths
    input_path = os.path.join(project_root, 'data', 'processed', 'patients_cleaned.csv')
    output_dir = os.path.join(project_root, 'data', 'processed')
    
    # Allow command line arguments
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    
    if os.path.exists(input_path):
        X, y = prepare_dataset(input_path, output_dir)
        print("\nFeatures sample:")
        print(X.head())
        print("\nTarget distribution:")
        print(y.value_counts())
    else:
        print(f"Input file not found: {input_path}")
        print("Please run clean_dataset.py first")
