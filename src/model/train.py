"""
Model Training Module

Implements training for multiple classification models:
- Random Forest
- Gradient Boosting
- Logistic Regression

All models provide probability outputs for patient response stratification.

Author: Data Science Team
Date: December 2024
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV
from typing import Dict, Tuple, Any, Optional
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import PatientDataset, load_dataset


class PatientResponseModel:
    """
    Probabilistic classification model for patient response stratification.
    
    Provides probability outputs like:
    "68% chance this patient is high responsive"
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the model.
        
        Args:
            model_type: Type of model ('random_forest', 'gradient_boosting', 'logistic')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.target_mapping = {'low': 0, 'optimal': 1, 'high': 2}
        self.inverse_mapping = {v: k for k, v in self.target_mapping.items()}
        
    def _create_model(self, class_weights: Dict = None) -> Any:
        """
        Create the base model.
        
        Args:
            class_weights: Dictionary of class weights
            
        Returns:
            Sklearn model object
        """
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight=class_weights,
                random_state=42,
                n_jobs=-1
            )
        
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        
        elif self.model_type == 'logistic':
            return LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=1000,
                class_weight=class_weights,
                random_state=42
            )
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        calibrate: bool = True
    ) -> 'PatientResponseModel':
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            calibrate: Whether to calibrate probabilities
            
        Returns:
            Self for chaining
        """
        print(f"Training {self.model_type} model...")
        
        self.feature_names = list(X_train.columns)
        
        # Handle missing values
        X_train = X_train.fillna(X_train.median())
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Calculate class weights
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        
        # Create and train model
        base_model = self._create_model(class_weights)
        
        if calibrate and self.model_type != 'logistic':
            # Calibrate probabilities for better probability estimates
            self.model = CalibratedClassifierCV(
                base_model, 
                method='isotonic', 
                cv=3
            )
        else:
            self.model = base_model
        
        self.model.fit(X_scaled, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(self.model, X_scaled, y_train, cv=5, scoring='accuracy')
        print(f"Cross-validation accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
   
        
        X = X.fillna(X.median())
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:

        # Step 1: Handle missing values
        X_clean = X.fillna(X.median())
        
        # Step 2: Scale features (must match training preprocessing)
        X_scaled = self.scaler.transform(X_clean)
        
        # Step 3: Get probabilities from sklearn model
        return self.model.predict_proba(X_scaled)
    
    def predict_with_explanation(self, X: pd.DataFrame) -> Dict:
        """
        Predict with human-readable explanation.
        
        Args:
            X: Feature DataFrame (single row or multiple)
            
        Returns:
            Dictionary with predictions and explanations
        """
        probas = self.predict_proba(X)
        predictions = self.predict(X)
        
        results = []
        for i, (proba, pred) in enumerate(zip(probas, predictions)):
            result = {
                'predicted_class': self.inverse_mapping[pred],
                'probabilities': {
                    'low': float(proba[0]),
                    'optimal': float(proba[1]),
                    'high': float(proba[2])
                },
                'explanation': self._generate_explanation(proba)
            }
            results.append(result)
        
        return results if len(results) > 1 else results[0]
    
    def _generate_explanation(self, probas: np.ndarray) -> str:
        """
        Generate human-readable explanation of prediction.
        
        Args:
            probas: Probability array for one sample
            
        Returns:
            String explanation
        """
        max_idx = np.argmax(probas)
        max_prob = probas[max_idx] * 100
        class_name = self.inverse_mapping[max_idx]
        
        return f"{max_prob:.0f}% chance this patient is {class_name} responsive"
    
    def save(self, filepath: str) -> None:
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'target_mapping': self.target_mapping
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'PatientResponseModel':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded PatientResponseModel
        """
        model_data = joblib.load(filepath)
        
        instance = cls(model_type=model_data['model_type'])
        instance.model = model_data['model']
        instance.scaler = model_data['scaler']
        instance.feature_names = model_data['feature_names']
        instance.target_mapping = model_data['target_mapping']
        instance.inverse_mapping = {v: k for k, v in model_data['target_mapping'].items()}
        
        return instance


def train_all_models(data_path: str, output_dir: str) -> Dict[str, PatientResponseModel]:
    """
    Train all model types and save them.
    
    Args:
        data_path: Path to the cleaned CSV data
        output_dir: Directory to save models
        
    Returns:
        Dictionary of trained models
    """
    # Load data
    dataset = load_dataset(data_path)
    X_train, X_test, y_train, y_test = dataset.split_data()
    
    models = {}
    model_types = ['random_forest', 'gradient_boosting', 'logistic']
    
    for model_type in model_types:
        print(f"\n{'='*50}")
        print(f"Training {model_type}")
        print('='*50)
        
        model = PatientResponseModel(model_type=model_type)
        model.train(X_train, y_train)
        
        # Evaluate on test set
        y_pred = model.predict(X_test)
        accuracy = (y_pred == y_test).mean()
        print(f"Test accuracy: {accuracy:.3f}")
        
        # Save model
        model_path = os.path.join(output_dir, f'{model_type}_model.joblib')
        model.save(model_path)
        
        models[model_type] = model
    
    # Determine best model
    best_model = max(models.items(), key=lambda x: (x[1].predict(X_test) == y_test).mean())
    print(f"\nBest model: {best_model[0]}")
    
    # Save best model as default
    best_path = os.path.join(output_dir, 'best_model.joblib')
    best_model[1].save(best_path)
    
    return models


if __name__ == "__main__":
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Paths
    data_path = os.path.join(project_root, 'data', 'processed', 'patients_cleaned.csv')
    output_dir = os.path.join(project_root, 'src', 'model', 'saved_models')
    
    if os.path.exists(data_path):
        models = train_all_models(data_path, output_dir)
        
        # Test prediction
        print("\n" + "="*50)
        print("Testing prediction")
        print("="*50)
        
        dataset = load_dataset(data_path)
        X, y = dataset.prepare_features()
        
        # Get a sample
        sample = X.iloc[[0]]
        print(f"\nSample features:\n{sample.to_dict('records')[0]}")
        
        # Predict with best model
        best_model = PatientResponseModel.load(os.path.join(output_dir, 'best_model.joblib'))
        result = best_model.predict_with_explanation(sample)
        print(f"\nPrediction result:\n{result}")
    else:
        print(f"Data file not found: {data_path}")
        print("Please run preprocessing scripts first")
