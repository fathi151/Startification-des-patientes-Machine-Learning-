# IVF Patient Response Stratification

A machine learning project for predicting patient response to IVF (In Vitro Fertilization) treatment. The model stratifies patients into **low**, **optimal**, or **high** response categories with probability outputs for clinical decision support.

## 📋 Project Overview

This project implements:
- **PDF Data Extraction**: Extract medical data from unstructured PDF files
- **Data Preprocessing**: Cleaning, anonymization, and feature engineering
- **Exploratory Data Analysis**: Pattern discovery and medical insights
- **ML Model**: Probabilistic classification with interpretability (SHAP)
- **API**: FastAPI-based inference endpoint
- **UI**: Streamlit web interface for predictions

## 🏗️ Project Structure

```
├── README.md
├── requirements.txt
│
├── data
│   ├── raw/                    # Original data files
│   └── processed/              # Cleaned and processed data
│
├── src
│   ├── preprocessing/
│   │   ├── pdf_extractor.py    # PDF data extraction
│   │   ├── clean_dataset.py    # Data cleaning and anonymization
│   │   └── feature_engineering.py
│   │
│   ├── model/
│   │   ├── dataset.py          # Data loading utilities
│   │   ├── train.py            # Model training
│   │   ├── evaluate.py         # Model evaluation
│   │   ├── predict.py          # Inference script
│   │   └── saved_models/       # Saved model files
│   │
│   ├── api/
│   │   └── app.py              # FastAPI application
│   │
│   └── ui/
│       └── streamlit_app.py    # Streamlit UI
│
├── notebooks/
│   └── model_training.ipynb    # Jupyter notebook for model training
│
└── tests/
    └── test_model.py           # Unit tests
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd ivf-patient-stratification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

```bash
# Extract data from PDF (if needed)
python src/preprocessing/pdf_extractor.py

# Clean and preprocess data
python src/preprocessing/clean_dataset.py
```

### 3. Train Model

```bash
# Train the model
python src/model/train.py

# Or use the Jupyter notebook
jupyter notebook notebooks/model_training.ipynb
```

### 4. Evaluate Model

```bash
python src/model/evaluate.py
```

### 5. Run API

```bash
cd src/api
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 6. Run UI

```bash
streamlit run src/ui/streamlit_app.py
```

## 📊 Features

| Feature | Description | Type |
|---------|-------------|------|
| Age | Patient age | Numeric |
| Protocol | Stimulation protocol (fixed antagonist, flexible antagonist, agonist) | Categorical |
| AMH | Anti-Müllerian Hormone level | Numeric |
| n_Follicles | Number of follicles | Numeric |
| E2_day5 | Estradiol level on day 5 | Numeric |
| AFC | Antral Follicle Count | Numeric |
| cycle_number | Treatment cycle number | Numeric |

## 🎯 Target Classes

- **Low**: Poor ovarian response
- **Optimal**: Normal ovarian response  
- **High**: High ovarian response (risk of OHSS)

## 📈 Model Performance

The model provides:
- Probability outputs for each class
- SHAP-based feature importance explanations
- Calibrated probability estimates

## 🔬 Clinical Applications

- Pre-treatment patient counseling
- Protocol selection optimization
- Risk assessment for OHSS
- Resource allocation planning

## 📚 References

1. Poseidon Group. A new stratification for ovarian reserve and response. *Fertil Steril.* 2016
2. La Marca A, et al. AMH as marker of ovarian reserve. *Hum Reprod Update.* 2010

## 📄 License

MIT License
