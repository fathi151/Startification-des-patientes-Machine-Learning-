"""
Model Evaluation Module

Comprehensive evaluation metrics:
- Accuracy, Precision, Recall, F1
- Confusion Matrix
- Calibration analysis
- SHAP feature importance

Author: Data Science Team
Date: December 2024
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, 
    roc_auc_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.train import PatientResponseModel
from model.dataset import load_dataset


class ModelEvaluator:
    """
    Comprehensive model evaluation class.
    """
    
    def __init__(self, model: PatientResponseModel):
        """
        Initialize evaluator.
        
        Args:
            model: Trained PatientResponseModel
        """
        self.model = model
        self.results = {}
        self.target_names = ['low', 'optimal', 'high']
        
    def evaluate(
        self, 
        X_test: pd.DataFrame, 
        y_test: pd.Series
    ) -> Dict:
        """
        Run comprehensive evaluation.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Predictions
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)
        
        # Basic metrics
        self.results['accuracy'] = accuracy_score(y_test, y_pred)
        self.results['precision_macro'] = precision_score(y_test, y_pred, average='macro')
        self.results['recall_macro'] = recall_score(y_test, y_pred, average='macro')
        self.results['f1_macro'] = f1_score(y_test, y_pred, average='macro')
        
        # Per-class metrics
        self.results['precision_per_class'] = precision_score(y_test, y_pred, average=None)
        self.results['recall_per_class'] = recall_score(y_test, y_pred, average=None)
        self.results['f1_per_class'] = f1_score(y_test, y_pred, average=None)
        
        # Confusion matrix
        self.results['confusion_matrix'] = confusion_matrix(y_test, y_pred)
        
        # Classification report
        self.results['classification_report'] = classification_report(
            y_test, y_pred, 
            target_names=self.target_names
        )
        
        # Calibration metrics (Brier score)
        brier_scores = []
        for i in range(3):
            y_binary = (y_test == i).astype(int)
            brier = brier_score_loss(y_binary, y_proba[:, i])
            brier_scores.append(brier)
        self.results['brier_scores'] = brier_scores
        self.results['mean_brier_score'] = np.mean(brier_scores)
        
        return self.results
    
    def print_report(self) -> None:
        """
        Print formatted evaluation report.
        """
        print("=" * 60)
        print("MODEL EVALUATION REPORT")
        print("=" * 60)
        
        print(f"\n📊 OVERALL METRICS")
        print("-" * 40)
        print(f"Accuracy:           {self.results['accuracy']:.4f}")
        print(f"Precision (macro):  {self.results['precision_macro']:.4f}")
        print(f"Recall (macro):     {self.results['recall_macro']:.4f}")
        print(f"F1 Score (macro):   {self.results['f1_macro']:.4f}")
        
        print(f"\n📋 PER-CLASS METRICS")
        print("-" * 40)
        for i, name in enumerate(self.target_names):
            print(f"\n{name.upper()}:")
            print(f"  Precision: {self.results['precision_per_class'][i]:.4f}")
            print(f"  Recall:    {self.results['recall_per_class'][i]:.4f}")
            print(f"  F1 Score:  {self.results['f1_per_class'][i]:.4f}")
        
        print(f"\n🎯 CALIBRATION METRICS")
        print("-" * 40)
        for i, name in enumerate(self.target_names):
            print(f"Brier Score ({name}): {self.results['brier_scores'][i]:.4f}")
        print(f"Mean Brier Score: {self.results['mean_brier_score']:.4f}")
        
        print(f"\n📝 CLASSIFICATION REPORT")
        print("-" * 40)
        print(self.results['classification_report'])
        
        print(f"\n🔢 CONFUSION MATRIX")
        print("-" * 40)
        print(f"Rows: Actual, Columns: Predicted")
        print(f"Classes: {self.target_names}")
        print(self.results['confusion_matrix'])
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            save_path: Path to save the figure
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            self.results['confusion_matrix'],
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.target_names,
            yticklabels=self.target_names
        )
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        plt.close()
    
    def plot_calibration_curve(
        self, 
        X_test: pd.DataFrame, 
        y_test: pd.Series,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot calibration curves for each class.
        
        Args:
            X_test: Test features
            y_test: Test targets
            save_path: Path to save the figure
        """
        y_proba = self.model.predict_proba(X_test)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for i, (ax, name) in enumerate(zip(axes, self.target_names)):
            y_binary = (y_test == i).astype(int)
            
            # Calculate calibration curve
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_binary, y_proba[:, i], n_bins=10
            )
            
            ax.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
            ax.plot(mean_predicted_value, fraction_of_positives, 's-', label='Model')
            ax.set_xlabel('Mean Predicted Probability')
            ax.set_ylabel('Fraction of Positives')
            ax.set_title(f'Calibration: {name}')
            ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Calibration curve saved to {save_path}")
        plt.close()
    
    def get_medical_interpretation(self) -> str:
        """
        Generate medical interpretation of results.
        
        Returns:
            String with medical interpretation
        """
        interpretation = []
        
        interpretation.append("=" * 60)
        interpretation.append("MEDICAL INTERPRETATION OF MODEL RESULTS")
        interpretation.append("=" * 60)
        
        # Overall performance
        acc = self.results['accuracy']
        if acc >= 0.8:
            interpretation.append(f"\n✅ Model shows GOOD overall performance ({acc:.1%} accuracy)")
        elif acc >= 0.7:
            interpretation.append(f"\n⚠️ Model shows MODERATE performance ({acc:.1%} accuracy)")
        else:
            interpretation.append(f"\n❌ Model shows LIMITED performance ({acc:.1%} accuracy)")
        
        # Per-class analysis
        interpretation.append("\n📊 CLASS-SPECIFIC ANALYSIS:")
        
        # Low responders (important for patient counseling)
        low_recall = self.results['recall_per_class'][0]
        interpretation.append(f"\n• LOW RESPONDERS (Recall: {low_recall:.1%})")
        if low_recall >= 0.8:
            interpretation.append("  ✓ Good at identifying patients who may need adjusted protocols")
        else:
            interpretation.append("  ⚠ May miss some low responders - consider additional clinical factors")
        
        # Optimal responders
        optimal_f1 = self.results['f1_per_class'][1]
        interpretation.append(f"\n• OPTIMAL RESPONDERS (F1: {optimal_f1:.1%})")
        if optimal_f1 >= 0.7:
            interpretation.append("  ✓ Reliably identifies patients likely to respond well")
        else:
            interpretation.append("  ⚠ Some uncertainty in optimal response prediction")
        
        # High responders (OHSS risk)
        high_precision = self.results['precision_per_class'][2]
        high_recall = self.results['recall_per_class'][2]
        interpretation.append(f"\n• HIGH RESPONDERS / OHSS RISK (Precision: {high_precision:.1%}, Recall: {high_recall:.1%})")
        if high_recall >= 0.8:
            interpretation.append("  ✓ Good at identifying patients at risk of hyperstimulation")
        else:
            interpretation.append("  ⚠ May miss some high responders - recommend additional monitoring")
        
        # Calibration
        mean_brier = self.results['mean_brier_score']
        interpretation.append(f"\n📈 PROBABILITY CALIBRATION (Brier Score: {mean_brier:.4f})")
        if mean_brier < 0.15:
            interpretation.append("  ✓ Probability estimates are well-calibrated for clinical use")
        else:
            interpretation.append("  ⚠ Probability estimates should be interpreted with caution")
        
        # Clinical recommendations
        interpretation.append("\n🏥 CLINICAL RECOMMENDATIONS:")
        interpretation.append("  • Use model predictions as one factor in clinical decision-making")
        interpretation.append("  • Consider AMH, AFC, and age as primary predictors")
        interpretation.append("  • For borderline cases, recommend additional monitoring")
        interpretation.append("  • High response predictions warrant OHSS prevention protocols")
        
        return "\n".join(interpretation)
    
    def save_results(self, output_dir: str) -> None:
        """
        Save all evaluation results and plots.
        
        Args:
            output_dir: Directory to save results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save metrics
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision (macro)', 'Recall (macro)', 'F1 (macro)', 'Mean Brier Score'],
            'Value': [
                self.results['accuracy'],
                self.results['precision_macro'],
                self.results['recall_macro'],
                self.results['f1_macro'],
                self.results['mean_brier_score']
            ]
        })
        metrics_df.to_csv(os.path.join(output_dir, 'metrics.csv'), index=False)
        
        # Save confusion matrix
        cm_df = pd.DataFrame(
            self.results['confusion_matrix'],
            index=self.target_names,
            columns=self.target_names
        )
        cm_df.to_csv(os.path.join(output_dir, 'confusion_matrix.csv'))
        
        # Save medical interpretation
        with open(os.path.join(output_dir, 'medical_interpretation.txt'), 'w') as f:
            f.write(self.get_medical_interpretation())
        
        print(f"Results saved to {output_dir}")


def evaluate_model(model_path: str, data_path: str, output_dir: str) -> Dict:
    """
    Main function to evaluate a trained model.
    
    Args:
        model_path: Path to saved model
        data_path: Path to test data
        output_dir: Directory to save results
        
    Returns:
        Dictionary of evaluation results
    """
    # Load model
    model = PatientResponseModel.load(model_path)
    print(f"Loaded model from {model_path}")
    
    # Load data
    dataset = load_dataset(data_path)
    X_train, X_test, y_train, y_test = dataset.split_data()
    print(f"Test set size: {len(X_test)}")
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(X_test, y_test)
    
    # Print report
    evaluator.print_report()
    
    # Print medical interpretation
    print(evaluator.get_medical_interpretation())
    
    # Save results
    evaluator.save_results(output_dir)
    
    # Generate plots
    evaluator.plot_confusion_matrix(os.path.join(output_dir, 'confusion_matrix.png'))
    evaluator.plot_calibration_curve(X_test, y_test, os.path.join(output_dir, 'calibration_curve.png'))
    
    return results


if __name__ == "__main__":
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Paths
    model_path = os.path.join(project_root, 'src', 'model', 'saved_models', 'best_model.joblib')
    data_path = os.path.join(project_root, 'data', 'processed', 'patients_cleaned.csv')
    output_dir = os.path.join(project_root, 'src', 'model', 'evaluation_results')
    
    if os.path.exists(model_path) and os.path.exists(data_path):
        results = evaluate_model(model_path, data_path, output_dir)
    else:
        print("Model or data file not found.")
        print(f"Model path: {model_path}")
        print(f"Data path: {data_path}")
        print("Please train a model first using train.py")
