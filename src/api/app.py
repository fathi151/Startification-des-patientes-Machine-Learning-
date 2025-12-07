"""
FastAPI Application for IVF Patient Response Prediction

This API provides endpoints for:
- Patient response prediction with probabilities
- Feature importance explanations
- Batch predictions

Author: Data Science Team
Date: December 2024
"""

import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import uvicorn

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.predict import PatientPredictor


# Pydantic models for request/response
class PatientInput(BaseModel):
    """Input model for patient data."""
    Age: float = Field(..., ge=18, le=50, description="Patient age in years")
    AMH: float = Field(..., ge=0, le=20, description="Anti-Müllerian Hormone level (ng/mL)")
    n_Follicles: float = Field(..., ge=0, le=50, description="Number of follicles")
    E2_day5: float = Field(..., ge=0, le=10000, description="Estradiol level on day 5 (pg/mL)")
    AFC: float = Field(..., ge=0, le=50, description="Antral Follicle Count")
    cycle_number: int = Field(default=1, ge=1, le=10, description="Cycle attempt number")
    Protocol: str = Field(
        default="flexible antagonist",
        description="Stimulation protocol (fixed antagonist, flexible antagonist, agonist)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "Age": 32.0,
                "AMH": 2.5,
                "n_Follicles": 15.0,
                "E2_day5": 750.0,
                "AFC": 12.0,
                "cycle_number": 1,
                "Protocol": "flexible antagonist"
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predicted_class: str
    probabilities: Dict[str, float]
    explanation: str
    feature_importance: Optional[Dict[str, float]] = None
    top_features: Optional[List[str]] = None


class BatchPredictionInput(BaseModel):
    """Input model for batch predictions."""
    patients: List[PatientInput]


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    version: str


# Initialize FastAPI app
app = FastAPI(
    title="IVF Patient Response Prediction API",
    description="""
    API for predicting patient response to IVF treatment.
    
    ## Features
    - Predict patient response (low, optimal, high)
    - Get probability estimates for each class
    - Understand feature importance with SHAP values
    
    ## Classes
    - **Low**: Poor ovarian response - may need protocol adjustment
    - **Optimal**: Normal response - good prognosis
    - **High**: High response - OHSS risk, needs monitoring
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor: Optional[PatientPredictor] = None


@app.on_event("startup")
async def load_model():
    """Load model on startup."""
    global predictor
    
    # Find model path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    model_path = os.path.join(project_root, 'src', 'model', 'saved_models', 'best_model.joblib')
    
    # Alternative path if running from src/api
    if not os.path.exists(model_path):
        model_path = os.path.join(current_dir, '..', 'model', 'saved_models', 'best_model.joblib')
    
    if os.path.exists(model_path):
        predictor = PatientPredictor(model_path)
        print(f"Model loaded from {model_path}")
    else:
        print(f"Warning: Model not found at {model_path}")
        print("API will return errors until model is trained")


@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        version="1.0.0"
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(patient: PatientInput):
    """
    Predict patient response to IVF treatment.
    
    Returns the predicted response class (low, optimal, high) with
    probability estimates and an explanation.
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        # Convert to dict
        patient_data = patient.model_dump()
        
        # Get prediction with SHAP
        result = predictor.predict_with_shap(patient_data)
        
        return PredictionResponse(
            predicted_class=result['predicted_class'],
            probabilities=result['probabilities'],
            explanation=result['explanation'],
            feature_importance=result.get('feature_importance'),
            top_features=result.get('top_features')
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(batch: BatchPredictionInput):
    """
    Predict patient response for multiple patients.
    
    Returns predictions for all patients in the batch.
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    try:
        results = []
        for patient in batch.patients:
            patient_data = patient.model_dump()
            result = predictor.predict_with_shap(patient_data)
            
            results.append(PredictionResponse(
                predicted_class=result['predicted_class'],
                probabilities=result['probabilities'],
                explanation=result['explanation'],
                feature_importance=result.get('feature_importance'),
                top_features=result.get('top_features')
            ))
        
        return results
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/model/info")
async def model_info():
    """Get model information."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    
    return {
        "model_type": predictor.model.model_type,
        "feature_names": predictor.model.feature_names,
        "target_classes": list(predictor.model.target_mapping.keys()),
        "shap_available": predictor.shap_explainer is not None
    }


@app.get("/protocols")
async def get_protocols():
    """Get list of valid protocols."""
    return {
        "protocols": [
            "fixed antagonist",
            "flexible antagonist",
            "agonist"
        ],
        "description": {
            "fixed antagonist": "GnRH antagonist starting on fixed day (usually day 5-6)",
            "flexible antagonist": "GnRH antagonist starting based on follicle size",
            "agonist": "GnRH agonist long protocol"
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
