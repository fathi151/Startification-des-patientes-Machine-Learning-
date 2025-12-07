"""
Dataset Module

Handles data loading and preparation for model training.

Author: Data Science Team
Date: December 2024
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Optional
import joblib


class PatientDataset:
    """
    Dataset class for IVF patient data.
    
    Attributes:
        df (pd.DataFrame): The patient dataset
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target vector
    """
    
    def __init__(self, data_path: str = None, df: pd.DataFrame = None):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to CSV file
            df: DataFrame to use directly
        """
        if df is not None:
            self.df = df.copy()
        elif data_path and os.path.exists(data_path):
            self.df = pd.read_csv(data_path)
        else:
            raise ValueError("Must provide either data_path or df")
        
        self.X = None
        self.y = None
        self.feature_names = None
        self.target_mapping = {'low': 0, 'optimal': 1, 'high': 2}
        self.inverse_target_mapping = {v: k for k, v in self.target_mapping.items()}
        
    def prepare_features(self, include_engineered: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target from the dataset.
        
        Args:
            include_engineered: Whether to include engineered features
            
        Returns:
            Tuple of features and target
        """
        df = self.df.copy()
        
        # Define base numeric features
        numeric_features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC', 'cycle_number']
        numeric_features = [f for f in numeric_features if f in df.columns]
        
        # Handle target encoding
        if 'Patient Response' in df.columns:
            df['target'] = df['Patient Response'].map(self.target_mapping)
        elif 'target' not in df.columns:
            raise ValueError("No target column found")
        
        # Handle Protocol encoding
        if 'Protocol' in df.columns:
            protocol_dummies = pd.get_dummies(df['Protocol'], prefix='protocol')
            df = pd.concat([df, protocol_dummies], axis=1)
        
        # Get all feature columns (numeric + encoded protocol)
        feature_cols = numeric_features.copy()
        protocol_cols = [col for col in df.columns if col.startswith('protocol_')]
        feature_cols.extend(protocol_cols)
        
        # Add engineered features if requested
        if include_engineered:
            # AMH to AFC ratio
            if 'AMH' in df.columns and 'AFC' in df.columns:
                df['amh_afc_ratio'] = df['AMH'] / (df['AFC'] + 0.1)
                feature_cols.append('amh_afc_ratio')
            
            # E2 per follicle
            if 'E2_day5' in df.columns and 'n_Follicles' in df.columns:
                df['e2_per_follicle'] = df['E2_day5'] / (df['n_Follicles'] + 0.1)
                feature_cols.append('e2_per_follicle')
        
        self.feature_names = feature_cols
        self.X = df[feature_cols]
        self.y = df['target']
        
        return self.X, self.y
    
    def split_data(
        self, 
        test_size: float = 0.2, 
        random_state: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.
        
        Args:
            test_size: Proportion of test set
            random_state: Random seed
            stratify: Whether to stratify by target
            
        Returns:
            Tuple of X_train, X_test, y_train, y_test
        """
        if self.X is None:
            self.prepare_features()
        
        stratify_y = self.y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_y
        )
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names(self) -> list:
        """
        Get list of feature names.
        
        Returns:
            List of feature names
        """
        return self.feature_names
    
    def get_target_mapping(self) -> Dict:
        """
        Get target label mapping.
        
        Returns:
            Dictionary mapping labels to integers
        """
        return self.target_mapping
    
    def decode_predictions(self, predictions: np.ndarray) -> list:
        """
        Convert numeric predictions back to labels.
        
        Args:
            predictions: Array of numeric predictions
            
        Returns:
            List of label strings
        """
        return [self.inverse_target_mapping[p] for p in predictions]
    
    def get_class_weights(self) -> Dict:
        """
        Calculate class weights for imbalanced data.
        
        Returns:
            Dictionary of class weights
        """
        if self.y is None:
            self.prepare_features()
        
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(self.y)
        weights = compute_class_weight('balanced', classes=classes, y=self.y)
        
        return dict(zip(classes, weights))


def load_dataset(data_path: str) -> PatientDataset:
    """
    Load and prepare the patient dataset.
    
    Args:
        data_path: Path to CSV file
        
    Returns:
        PatientDataset object
    """
    dataset = PatientDataset(data_path=data_path)
    dataset.prepare_features()
    return dataset


if __name__ == "__main__":
    # Test dataset loading
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(project_root, 'data', 'processed', 'patients_cleaned.csv')
    
    if os.path.exists(data_path):
        dataset = load_dataset(data_path)
        X_train, X_test, y_train, y_test = dataset.split_data()
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Features: {dataset.get_feature_names()}")
        print(f"Class weights: {dataset.get_class_weights()}")
    else:
        print(f"Data file not found: {data_path}")
