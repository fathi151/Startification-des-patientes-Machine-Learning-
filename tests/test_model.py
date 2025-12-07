"""
Unit Tests for IVF Patient Response Model

Tests:
- Data preprocessing
- Model training
- Prediction functionality
- API endpoints

Author: Data Science Team
Date: December 2024
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))


class TestDataCleaner:
    """Tests for data cleaning functionality."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'patient_id': ['John D', 'Jane S', 'Bob M'],
            'cycle_number': [1, 2, 1],
            'Age': [32.0, 28.0, np.nan],
            'Protocol': ['flex anta', 'fixed antagonist', 'agoni'],
            'AMH': [2.5, 1.8, 3.2],
            'n_Follicles': [15.0, 10.0, 20.0],
            'E2_day5': [750.0, np.nan, 900.0],
            'AFC': [12.0, 8.0, 15.0],
            'Patient Response': ['optimal', 'low', 'high']
        })
    
    def test_anonymize_patient_ids(self, sample_data):
        """Test patient ID anonymization."""
        from preprocessing.clean_dataset import DataCleaner
        
        cleaner = DataCleaner(sample_data)
        cleaner.anonymize_patient_ids()
        
        # Check IDs are in correct format
        for pid in cleaner.df['patient_id']:
            assert pid.startswith('25')
            assert len(pid) == 5
    
    def test_standardize_protocols(self, sample_data):
        """Test protocol standardization."""
        from preprocessing.clean_dataset import DataCleaner
        
        cleaner = DataCleaner(sample_data)
        cleaner.standardize_protocols()
        
        valid_protocols = ['fixed antagonist', 'flexible antagonist', 'agonist']
        for protocol in cleaner.df['Protocol']:
            assert protocol in valid_protocols
    
    def test_handle_missing_values(self, sample_data):
        """Test missing value handling."""
        from preprocessing.clean_dataset import DataCleaner
        
        cleaner = DataCleaner(sample_data)
        cleaner.handle_missing_values(strategy='median')
        
        # Check no missing values in numeric columns
        numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
        for col in numeric_cols:
            assert cleaner.df[col].isnull().sum() == 0


class TestFeatureEngineer:
    """Tests for feature engineering functionality."""
    
    @pytest.fixture
    def cleaned_data(self):
        """Create cleaned sample data."""
        return pd.DataFrame({
            'patient_id': ['25001', '25002', '25003'],
            'cycle_number': [1, 2, 1],
            'Age': [32.0, 28.0, 35.0],
            'Protocol': ['flexible antagonist', 'fixed antagonist', 'agonist'],
            'AMH': [2.5, 1.8, 3.2],
            'n_Follicles': [15.0, 10.0, 20.0],
            'E2_day5': [750.0, 500.0, 900.0],
            'AFC': [12.0, 8.0, 15.0],
            'Patient Response': ['optimal', 'low', 'high']
        })
    
    def test_encode_protocol(self, cleaned_data):
        """Test protocol encoding."""
        from preprocessing.feature_engineering import FeatureEngineer
        
        engineer = FeatureEngineer(cleaned_data)
        engineer.encode_protocol()
        
        # Check protocol columns exist
        protocol_cols = [col for col in engineer.df.columns if col.startswith('protocol_')]
        assert len(protocol_cols) > 0
        assert 'Protocol' not in engineer.df.columns
    
    def test_encode_target(self, cleaned_data):
        """Test target encoding."""
        from preprocessing.feature_engineering import FeatureEngineer
        
        engineer = FeatureEngineer(cleaned_data)
        engineer.encode_target()
        
        assert 'target' in engineer.df.columns
        assert set(engineer.df['target'].unique()).issubset({0, 1, 2})
    
    def test_create_features(self, cleaned_data):
        """Test feature creation."""
        from preprocessing.feature_engineering import FeatureEngineer
        
        engineer = FeatureEngineer(cleaned_data)
        engineer.create_features()
        
        # Check new features exist
        assert 'amh_afc_ratio' in engineer.df.columns
        assert 'e2_per_follicle' in engineer.df.columns


class TestPatientDataset:
    """Tests for dataset functionality."""
    
    @pytest.fixture
    def sample_df(self):
        """Create sample dataframe."""
        return pd.DataFrame({
            'patient_id': ['25001', '25002', '25003', '25004'],
            'cycle_number': [1, 2, 1, 3],
            'Age': [32.0, 28.0, 35.0, 30.0],
            'Protocol': ['flexible antagonist', 'fixed antagonist', 'agonist', 'flexible antagonist'],
            'AMH': [2.5, 1.8, 3.2, 2.0],
            'n_Follicles': [15.0, 10.0, 20.0, 12.0],
            'E2_day5': [750.0, 500.0, 900.0, 600.0],
            'AFC': [12.0, 8.0, 15.0, 10.0],
            'Patient Response': ['optimal', 'low', 'high', 'optimal']
        })
    
    def test_prepare_features(self, sample_df):
        """Test feature preparation."""
        from model.dataset import PatientDataset
        
        dataset = PatientDataset(df=sample_df)
        X, y = dataset.prepare_features()
        
        assert len(X) == len(sample_df)
        assert len(y) == len(sample_df)
        assert X.shape[1] > 0
    
    def test_split_data(self, sample_df):
        """Test data splitting."""
        from model.dataset import PatientDataset
        
        dataset = PatientDataset(df=sample_df)
        dataset.prepare_features()
        X_train, X_test, y_train, y_test = dataset.split_data(test_size=0.25)
        
        assert len(X_train) + len(X_test) == len(sample_df)
        assert len(y_train) + len(y_test) == len(sample_df)


class TestPatientResponseModel:
    """Tests for model functionality."""
    
    @pytest.fixture
    def training_data(self):
        """Create training data."""
        np.random.seed(42)
        n_samples = 100
        
        df = pd.DataFrame({
            'Age': np.random.uniform(25, 42, n_samples),
            'AMH': np.random.uniform(0.5, 5.0, n_samples),
            'n_Follicles': np.random.randint(1, 30, n_samples).astype(float),
            'E2_day5': np.random.uniform(200, 3000, n_samples),
            'AFC': np.random.randint(2, 25, n_samples).astype(float),
            'cycle_number': np.random.randint(1, 4, n_samples),
            'protocol_fixed antagonist': np.random.choice([0, 1], n_samples),
            'protocol_flexible antagonist': np.random.choice([0, 1], n_samples),
            'protocol_agonist': np.random.choice([0, 1], n_samples),
        })
        
        # Create target based on simple rules
        target = np.where(
            df['AMH'] < 1.5, 0,  # low
            np.where(df['AMH'] > 3.5, 2, 1)  # high or optimal
        )
        
        return df, pd.Series(target)
    
    def test_model_training(self, training_data):
        """Test model training."""
        from model.train import PatientResponseModel
        
        X_train, y_train = training_data
        
        model = PatientResponseModel(model_type='random_forest')
        model.train(X_train, y_train, calibrate=False)
        
        assert model.model is not None
        assert model.feature_names is not None
    
    def test_model_prediction(self, training_data):
        """Test model prediction."""
        from model.train import PatientResponseModel
        
        X_train, y_train = training_data
        
        model = PatientResponseModel(model_type='random_forest')
        model.train(X_train, y_train, calibrate=False)
        
        # Predict
        predictions = model.predict(X_train.head(5))
        assert len(predictions) == 5
        assert all(p in [0, 1, 2] for p in predictions)
    
    def test_model_probability(self, training_data):
        """Test probability prediction."""
        from model.train import PatientResponseModel
        
        X_train, y_train = training_data
        
        model = PatientResponseModel(model_type='random_forest')
        model.train(X_train, y_train, calibrate=False)
        
        # Get probabilities
        probas = model.predict_proba(X_train.head(5))
        
        assert probas.shape == (5, 3)
        assert np.allclose(probas.sum(axis=1), 1.0)
    
    def test_model_explanation(self, training_data):
        """Test prediction with explanation."""
        from model.train import PatientResponseModel
        
        X_train, y_train = training_data
        
        model = PatientResponseModel(model_type='random_forest')
        model.train(X_train, y_train, calibrate=False)
        
        # Get explanation
        result = model.predict_with_explanation(X_train.head(1))
        
        assert 'predicted_class' in result
        assert 'probabilities' in result
        assert 'explanation' in result
        assert result['predicted_class'] in ['low', 'optimal', 'high']


class TestModelEvaluator:
    """Tests for model evaluation."""
    
    @pytest.fixture
    def model_and_data(self):
        """Create model and test data."""
        from model.train import PatientResponseModel
        
        np.random.seed(42)
        n_samples = 100
        
        X = pd.DataFrame({
            'Age': np.random.uniform(25, 42, n_samples),
            'AMH': np.random.uniform(0.5, 5.0, n_samples),
            'n_Follicles': np.random.randint(1, 30, n_samples).astype(float),
            'E2_day5': np.random.uniform(200, 3000, n_samples),
            'AFC': np.random.randint(2, 25, n_samples).astype(float),
            'cycle_number': np.random.randint(1, 4, n_samples),
        })
        
        y = pd.Series(np.random.choice([0, 1, 2], n_samples))
        
        model = PatientResponseModel(model_type='random_forest')
        model.train(X, y, calibrate=False)
        
        return model, X, y
    
    def test_evaluate(self, model_and_data):
        """Test evaluation."""
        from model.evaluate import ModelEvaluator
        
        model, X, y = model_and_data
        
        evaluator = ModelEvaluator(model)
        results = evaluator.evaluate(X, y)
        
        assert 'accuracy' in results
        assert 'precision_macro' in results
        assert 'recall_macro' in results
        assert 'f1_macro' in results
        assert 'confusion_matrix' in results


def test_integration():
    """Integration test for full pipeline."""
    from model.train import PatientResponseModel
    from model.evaluate import ModelEvaluator
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 200
    
    X = pd.DataFrame({
        'Age': np.random.uniform(25, 42, n_samples),
        'AMH': np.random.uniform(0.5, 5.0, n_samples),
        'n_Follicles': np.random.randint(1, 30, n_samples).astype(float),
        'E2_day5': np.random.uniform(200, 3000, n_samples),
        'AFC': np.random.randint(2, 25, n_samples).astype(float),
        'cycle_number': np.random.randint(1, 4, n_samples),
    })
    
    y = pd.Series(np.where(
        X['AMH'] < 1.5, 0,
        np.where(X['AMH'] > 3.5, 2, 1)
    ))
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = PatientResponseModel(model_type='random_forest')
    model.train(X_train, y_train, calibrate=False)
    
    # Evaluate
    evaluator = ModelEvaluator(model)
    results = evaluator.evaluate(X_test, y_test)
    
    # Check basic metrics
    assert results['accuracy'] > 0.5  # Should be better than random
    assert results['f1_macro'] > 0
    
    print(f"Integration test passed! Accuracy: {results['accuracy']:.3f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
