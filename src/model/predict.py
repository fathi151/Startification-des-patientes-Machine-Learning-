"""
Prediction / Inference Module

Provides prediction functionality with SHAP explanations.

Author: Data Science Team
Date: December 2024
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.train import PatientResponseModel


class PatientPredictor:
    """
    Predictor class with SHAP explanations for patient response.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to saved model
        """
        self.model = PatientResponseModel.load(model_path)
        self.shap_explainer = None
        self._initialize_shap()
    
    def _initialize_shap(self) -> None:
        """
        Initialize SHAP explainer (if available).
        """
        try:
            import shap
            
            # Get the actual model (unwrap if calibrated)
            actual_model = self.model.model
            
            # If it's a CalibratedClassifierCV, extract the base estimator
            if hasattr(actual_model, 'calibrated_classifiers_'):
                print("Detected CalibratedClassifierCV, extracting base estimator...")
                actual_model = actual_model.calibrated_classifiers_[0].estimator
            
            # Check if it's a tree-based model
            model_name = type(actual_model).__name__
            
            if 'Forest' in model_name or 'Gradient' in model_name or hasattr(actual_model, 'estimators_'):
                print(f"Initializing TreeExplainer for {model_name}...")
                self.shap_explainer = shap.TreeExplainer(actual_model)
                print("✅ SHAP TreeExplainer initialized successfully")
            elif 'Logistic' in model_name or 'Linear' in model_name:
                print(f"Detected linear model ({model_name}), using feature importance fallback...")
                self.shap_explainer = None  # Will use coefficients instead
            else:
                print(f"Model type {model_name} - SHAP explainer not supported")
                self.shap_explainer = None
                
        except ImportError:
            print("⚠️ SHAP not available. Install with: pip install shap")
            self.shap_explainer = None
        except Exception as e:
            print(f"⚠️ SHAP initialization failed: {e}")
            self.shap_explainer = None
    
    def predict(self, patient_data: Union[pd.DataFrame, Dict]) -> Dict:
        """
        Make prediction for a patient.
        
        Args:
            patient_data: DataFrame or dict with patient features
            
        Returns:
            Dictionary with prediction results
        """
        # Convert dict to DataFrame if needed
        if isinstance(patient_data, dict):
            patient_data = pd.DataFrame([patient_data])
        
        # Ensure correct feature order
        patient_data = self._prepare_features(patient_data)
        
        # Get prediction and probabilities
        result = self.model.predict_with_explanation(patient_data)
        
        return result
    
    def predict_with_shap(self, patient_data: Union[pd.DataFrame, Dict]) -> Dict:
        """
        Make prediction with SHAP feature importance.
        
        Args:
            patient_data: DataFrame or dict with patient features
            
        Returns:
            Dictionary with prediction and SHAP values
        """
        # Convert dict to DataFrame if needed
        if isinstance(patient_data, dict):
            patient_data = pd.DataFrame([patient_data])
        
        # Prepare features
        patient_data = self._prepare_features(patient_data)
        
        # Get base prediction
        result = self.model.predict_with_explanation(patient_data)
        
        # Try SHAP first, then fallback to feature_importances_
        feature_importance = None
        
        # Method 1: SHAP values
        if self.shap_explainer is not None:
            try:
                print("Computing SHAP values...")
                # Scale features
                X_scaled = self.model.scaler.transform(patient_data)
                
                # Get SHAP values
                shap_values = self.shap_explainer.shap_values(X_scaled)
                
                # Get predicted class
                pred_class = list(self.model.target_mapping.keys()).index(result['predicted_class'])
                
                # Get SHAP values for predicted class
                if isinstance(shap_values, list):
                    class_shap = shap_values[pred_class][0]
                else:
                    class_shap = shap_values[0]
                
                # Create feature importance dict
                feature_importance = {}
                for i, (name, value) in enumerate(zip(self.model.feature_names, class_shap)):
                    feature_importance[name] = float(value)
                
                print("✅ SHAP values computed successfully")
                
            except Exception as e:
                print(f"⚠️ SHAP computation failed: {e}")
                feature_importance = None
        
        # Method 2: Fallback to feature_importances_ (for tree models)
        if feature_importance is None:
            try:
                print("Trying feature_importances_ fallback...")
                
                # Get the actual model
                actual_model = self.model.model
                if hasattr(actual_model, 'calibrated_classifiers_'):
                    actual_model = actual_model.calibrated_classifiers_[0].estimator
                
                # Check if model has feature_importances_
                if hasattr(actual_model, 'feature_importances_'):
                    importances = actual_model.feature_importances_
                    feature_importance = {}
                    for name, imp in zip(self.model.feature_names, importances):
                        feature_importance[name] = float(imp)
                    print("✅ Feature importances extracted successfully")
                
                # For Logistic Regression, use coefficients
                elif hasattr(actual_model, 'coef_'):
                    pred_class = list(self.model.target_mapping.keys()).index(result['predicted_class'])
                    coefs = actual_model.coef_[pred_class]
                    feature_importance = {}
                    for name, coef in zip(self.model.feature_names, coefs):
                        feature_importance[name] = float(coef)
                    print("✅ Logistic coefficients extracted successfully")
                    
            except Exception as e:
                print(f"⚠️ Feature importance fallback failed: {e}")
        
        # Sort by absolute importance if we have it
        if feature_importance is not None:
            sorted_importance = dict(sorted(
                feature_importance.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            ))
            
            result['feature_importance'] = sorted_importance
            result['top_features'] = list(sorted_importance.keys())[:5]
        else:
            print("❌ No feature importance available")
            result['feature_importance'] = None
            result['top_features'] = None
        
        return result
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features to match model expectations.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Prepared DataFrame
        """
        # Handle Protocol encoding if needed
        if 'Protocol' in df.columns:
            protocol_dummies = pd.get_dummies(df['Protocol'], prefix='protocol')
            df = pd.concat([df.drop('Protocol', axis=1), protocol_dummies], axis=1)
        
        # Add missing protocol columns
        for col in self.model.feature_names:
            if col not in df.columns:
                if col.startswith('protocol_'):
                    df[col] = 0
                else:
                    df[col] = np.nan
        
        # Ensure correct column order
        df = df[self.model.feature_names]
        
        # Fill missing values with median from training data (stored in scaler)
        # For single row predictions, df.median() returns NaN, so we use scaler's mean
        median_values = pd.Series(self.model.scaler.mean_, index=self.model.feature_names)
        df = df.fillna(median_values)
        
        return df
    
    def batch_predict(self, patients_df: pd.DataFrame) -> List[Dict]:
        """
        Make predictions for multiple patients.
        
        Args:
            patients_df: DataFrame with multiple patients
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for idx, row in patients_df.iterrows():
            result = self.predict(row.to_frame().T)
            result['patient_index'] = idx
            results.append(result)
        return results
    
    def explain_prediction(self, result: Dict) -> str:
        """
        Generate detailed explanation of prediction.
        
        Args:
            result: Prediction result dictionary
            
        Returns:
            Human-readable explanation
        """
        explanation = []
        
        explanation.append("=" * 50)
        explanation.append("PATIENT RESPONSE PREDICTION")
        explanation.append("=" * 50)
        
        # Main prediction
        explanation.append(f"\n🎯 PREDICTION: {result['predicted_class'].upper()}")
        explanation.append(f"\n{result['explanation']}")
        
        # Probabilities
        explanation.append("\n📊 PROBABILITY BREAKDOWN:")
        for cls, prob in result['probabilities'].items():
            bar = "█" * int(prob * 20)
            explanation.append(f"  {cls:8s}: {bar} {prob*100:.1f}%")
        
        # Feature importance (if available)
        if result.get('feature_importance'):
            explanation.append("\n🔍 TOP INFLUENTIAL FACTORS:")
            for i, (feature, importance) in enumerate(list(result['feature_importance'].items())[:5]):
                direction = "↑" if importance > 0 else "↓"
                explanation.append(f"  {i+1}. {feature}: {direction} {abs(importance):.4f}")
        
        # Clinical interpretation
        explanation.append("\n🏥 CLINICAL INTERPRETATION:")
        pred = result['predicted_class']
        if pred == 'low':
            explanation.append("  • Patient may have reduced ovarian reserve")
            explanation.append("  • Consider adjusted stimulation protocol")
            explanation.append("  • May require higher FSH doses")
        elif pred == 'optimal':
            explanation.append("  • Patient expected to respond well to standard protocol")
            explanation.append("  • Good prognosis for oocyte retrieval")
        else:  # high
            explanation.append("  • Patient at risk for ovarian hyperstimulation (OHSS)")
            explanation.append("  • Consider mild stimulation protocol")
            explanation.append("  • Recommend close monitoring and GnRH agonist trigger")
        
        return "\n".join(explanation)


def run_inference(model_path: str, input_data: Dict) -> Dict:
    """
    Run inference on input data.
    
    Args:
        model_path: Path to saved model
        input_data: Dictionary with patient features
        
    Returns:
        Prediction result dictionary
    """
    predictor = PatientPredictor(model_path)
    result = predictor.predict_with_shap(input_data)
    
    print(predictor.explain_prediction(result))
    
    return result


if __name__ == "__main__":
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Model path
    model_path = os.path.join(project_root, 'src', 'model', 'saved_models', 'best_model.joblib')
    
    # Example patient data
    sample_patient = {
        'Age': 32.0,
        'AMH': 2.5,
        'n_Follicles': 15.0,
        'E2_day5': 750.0,
        'AFC': 12.0,
        'cycle_number': 1,
        'Protocol': 'flexible antagonist'
    }
    
    if os.path.exists(model_path):
        print("Running inference example...")
        result = run_inference(model_path, sample_patient)
    else:
        print(f"Model not found at: {model_path}")
        print("Please train a model first using train.py")
