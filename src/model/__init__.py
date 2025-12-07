"""
Model Package

Contains modules for machine learning:
- dataset: Data loading and preparation
- train: Model training
- evaluate: Model evaluation
- predict: Inference with explanations
"""

from .dataset import PatientDataset, load_dataset
from .train import PatientResponseModel, train_all_models
from .evaluate import ModelEvaluator, evaluate_model
from .predict import PatientPredictor, run_inference

__all__ = [
    'PatientDataset',
    'load_dataset',
    'PatientResponseModel',
    'train_all_models',
    'ModelEvaluator',
    'evaluate_model',
    'PatientPredictor',
    'run_inference'
]
