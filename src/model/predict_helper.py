"""
Helper functions for making predictions with proper preprocessing.
This module ensures sample data is preprocessed identically to training data.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path


def preprocess_sample_for_prediction(sample_data, scaler, encoder_dict, feature_cols):
    """
    Preprocess a sample (or batch of samples) for prediction.
    
    This function ensures the sample data is transformed exactly like the training data:
    1. Standardizes numeric features using the fitted scaler
    2. One-hot encodes categorical features using the fitted encoders
    3. Reorders columns to match training feature order
    
    Args:
        sample_data (pd.DataFrame): Raw sample data with columns: 
                                   Age, AMH, n_Follicles, E2_day5, AFC, cycle_number, Protocol
        scaler: Fitted StandardScaler object
        encoder_dict (dict): Dictionary of fitted LabelEncoders for categorical variables
        feature_cols (list): List of feature column names in correct order (from training)
    
    Returns:
        pd.DataFrame: Preprocessed sample data ready for model prediction
    
    Example:
        >>> sample = pd.DataFrame({
        ...     'Age': [32], 'AMH': [2.5], 'n_Follicles': [15],
        ...     'E2_day5': [800], 'AFC': [12], 'cycle_number': [1],
        ...     'Protocol': ['flexible_antagonist']
        ... })
        >>> sample_processed = preprocess_sample_for_prediction(
        ...     sample, scaler, encoder_dict, feature_cols
        ... )
    """
    
    # Make a copy to avoid modifying original
    sample = sample_data.copy()
    
    # Numeric columns to scale
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC', 'cycle_number']
    
    # Categorical columns to encode
    categorical_cols = ['Protocol']
    
    # ===== STEP 1: Handle numeric features =====
    # Scale numeric features
    sample[numeric_cols] = scaler.transform(sample[numeric_cols])
    
    # ===== STEP 2: Handle categorical features (One-hot encoding) =====
    # One-hot encode Protocol
    if 'Protocol' in sample.columns:
        protocol_encoded = pd.get_dummies(
            sample['Protocol'], 
            prefix='protocol',
            drop_first=False  # Keep all categories
        )
        
        # Ensure all expected protocol columns exist
        expected_protocol_cols = [col for col in feature_cols if col.startswith('protocol_')]
        for col in expected_protocol_cols:
            if col not in protocol_encoded.columns:
                protocol_encoded[col] = 0
        
        # Drop original Protocol column and add encoded versions
        sample = sample.drop('Protocol', axis=1)
        sample = pd.concat([sample, protocol_encoded], axis=1)
    
    # ===== STEP 3: Ensure correct column order and selection =====
    # Select only the features used in training, in the correct order
    sample = sample[feature_cols]
    
    return sample


def load_model_and_preprocessors(model_path, scaler_path, feature_cols_path):
    """
    Load trained model and preprocessing objects.
    
    Args:
        model_path (str): Path to saved model
        scaler_path (str): Path to saved scaler
        feature_cols_path (str): Path to saved feature columns list
    
    Returns:
        tuple: (model, scaler, feature_cols)
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_cols = joblib.load(feature_cols_path)
    
    return model, scaler, feature_cols


def make_prediction(sample_data, model, scaler, feature_cols):
    """
    Make a prediction for a single sample or batch of samples.
    
    Args:
        sample_data (pd.DataFrame): Raw sample data
        model: Trained classifier
        scaler: Fitted StandardScaler
        feature_cols (list): Feature column names in correct order
    
    Returns:
        dict: Prediction results containing:
            - 'prediction': Predicted class (low/optimal/high)
            - 'probabilities': Dict of class probabilities
            - 'confidence': Confidence score (max probability)
    """
    
    # Preprocess the sample
    sample_processed = preprocess_sample_for_prediction(
        sample_data, scaler, {}, feature_cols
    )
    
    # Make prediction
    prediction = model.predict(sample_processed)[0]
    probabilities = model.predict_proba(sample_processed)[0]
    
    # Get class labels
    class_labels = model.classes_
    
    # Create results dictionary
    results = {
        'prediction': prediction,
        'probabilities': {
            label: prob for label, prob in zip(class_labels, probabilities)
        },
        'confidence': float(np.max(probabilities))
    }
    
    return results


def batch_predict(samples_df, model, scaler, feature_cols):
    """
    Make predictions for multiple samples.
    
    Args:
        samples_df (pd.DataFrame): DataFrame with multiple samples
        model: Trained classifier
        scaler: Fitted StandardScaler
        feature_cols (list): Feature column names in correct order
    
    Returns:
        pd.DataFrame: Results with predictions and probabilities
    """
    
    # Preprocess all samples
    samples_processed = preprocess_sample_for_prediction(
        samples_df, scaler, {}, feature_cols
    )
    
    # Make predictions
    predictions = model.predict(samples_processed)
    probabilities = model.predict_proba(samples_processed)
    
    # Get class labels
    class_labels = model.classes_
    
    # Create results DataFrame
    results_df = pd.DataFrame({
        'prediction': predictions,
        'confidence': np.max(probabilities, axis=1)
    })
    
    # Add probability columns for each class
    for i, label in enumerate(class_labels):
        results_df[f'prob_{label}'] = probabilities[:, i]
    
    return results_df
