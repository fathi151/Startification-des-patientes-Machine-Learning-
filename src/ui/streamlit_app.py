"""
Streamlit UI for IVF Patient Response Prediction

A simple web interface for predicting patient response to IVF treatment.

Author: Data Science Team
Date: December 2024
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Page configuration
st.set_page_config(
    page_title="IVF Patient Response Predictor",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .low-response {
        background-color: #ffcccb;
        border: 2px solid #ff6b6b;
    }
    .optimal-response {
        background-color: #90EE90;
        border: 2px solid #32CD32;
    }
    .high-response {
        background-color: #FFD700;
        border: 2px solid #FFA500;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    """Load the prediction model."""
    try:
        from model.predict import PatientPredictor
        
        # Find model path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        model_path = os.path.join(project_root, 'src', 'model', 'saved_models', 'best_model.joblib')
        
        if not os.path.exists(model_path):
            model_path = os.path.join(current_dir, '..', 'model', 'saved_models', 'best_model.joblib')
        
        if os.path.exists(model_path):
            return PatientPredictor(model_path)
        else:
            st.error(f"Model not found at {model_path}")
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def create_probability_chart(probabilities):
    """Create a bar chart for probabilities."""
    fig = go.Figure()
    
    colors = {'low': '#ff6b6b', 'optimal': '#32CD32', 'high': '#FFA500'}
    
    for cls, prob in probabilities.items():
        fig.add_trace(go.Bar(
            x=[cls.capitalize()],
            y=[prob * 100],
            name=cls.capitalize(),
            marker_color=colors[cls],
            text=[f"{prob*100:.1f}%"],
            textposition='outside'
        ))
    
    fig.update_layout(
        title="Response Probability Distribution",
        yaxis_title="Probability (%)",
        xaxis_title="Response Category",
        showlegend=False,
        height=300,
        yaxis=dict(range=[0, 100])
    )
    
    return fig


def create_feature_importance_chart(feature_importance):
    """Create a bar chart for feature importance."""
    if not feature_importance:
        return None
    
    # Sort and take top 10
    sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
    
    features = [f[0] for f in sorted_features]
    values = [f[1] for f in sorted_features]
    colors = ['#32CD32' if v > 0 else '#ff6b6b' for v in values]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=values,
        y=features,
        orientation='h',
        marker_color=colors
    ))
    
    fig.update_layout(
        title="Feature Importance (SHAP Values)",
        xaxis_title="Impact on Prediction",
        yaxis_title="Feature",
        height=400
    )
    
    return fig


def main():
    # Header
    st.markdown('<p class="main-header">🏥 IVF Patient Response Predictor</p>', unsafe_allow_html=True)
    
    st.markdown("""
    This tool predicts patient response to IVF treatment based on clinical parameters.
    The model classifies patients into **Low**, **Optimal**, or **High** response categories.
    """)
    
    # Load model
    predictor = load_predictor()
    
    if predictor is None:
        st.warning("⚠️ Model not loaded. Please train the model first by running `python src/model/train.py`")
        st.stop()
    
    # Sidebar for input
    st.sidebar.header("📝 Patient Information")
    
    # Input fields
    age = st.sidebar.slider("Age (years)", 20, 45, 32)
    amh = st.sidebar.slider("AMH (ng/mL)", 0.1, 10.0, 2.5, 0.1)
    afc = st.sidebar.slider("AFC (Antral Follicle Count)", 1, 40, 12)
    n_follicles = st.sidebar.slider("Number of Follicles", 1, 50, 15)
    e2_day5 = st.sidebar.slider("E2 Day 5 (pg/mL)", 50, 5000, 750, 50)
    cycle_number = st.sidebar.selectbox("Cycle Number", [1, 2, 3, 4, 5], index=0)
    protocol = st.sidebar.selectbox(
        "Protocol",
        ["flexible antagonist", "fixed antagonist", "agonist"],
        index=0
    )
    
    # Predict button
    if st.sidebar.button("🔮 Predict Response", type="primary"):
        # Prepare input
        patient_data = {
            'Age': float(age),
            'AMH': float(amh),
            'n_Follicles': float(n_follicles),
            'E2_day5': float(e2_day5),
            'AFC': float(afc),
            'cycle_number': int(cycle_number),
            'Protocol': protocol
        }
        
        # Make prediction
        with st.spinner("Analyzing patient data..."):
            result = predictor.predict_with_shap(patient_data)
        
        # Display results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🎯 Prediction Result")
            
            # Prediction box
            pred_class = result['predicted_class']
            css_class = f"{pred_class}-response"
            
            st.markdown(f"""
            <div class="prediction-box {css_class}">
                <h2 style="text-align: center; margin: 0;">
                    {pred_class.upper()} RESPONSE
                </h2>
                <p style="text-align: center; font-size: 1.2rem; margin-top: 0.5rem;">
                    {result['explanation']}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Probability chart
            fig = create_probability_chart(result['probabilities'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🔍 Feature Analysis")
            
            # Feature importance chart
            if result.get('feature_importance'):
                fig = create_feature_importance_chart(result['feature_importance'])
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Feature importance not available for this model type")
            
            # Top contributing features
            if result.get('top_features'):
                st.markdown("**Top Contributing Features:**")
                for i, feature in enumerate(result['top_features'][:5], 1):
                    st.write(f"{i}. {feature}")
        
        # Clinical interpretation
        st.subheader("🏥 Clinical Interpretation")
        
        if pred_class == 'low':
            st.warning("""
            **Low Response Expected**
            - Patient may have reduced ovarian reserve
            - Consider adjusted stimulation protocol with higher gonadotropin doses
            - May benefit from growth hormone supplementation
            - Discuss realistic expectations regarding oocyte yield
            """)
        elif pred_class == 'optimal':
            st.success("""
            **Optimal Response Expected**
            - Patient likely to respond well to standard protocol
            - Good prognosis for adequate oocyte retrieval
            - Continue with planned stimulation protocol
            - Monitor for any unexpected responses
            """)
        else:  # high
            st.error("""
            **High Response - OHSS Risk**
            - Patient at risk for Ovarian Hyperstimulation Syndrome
            - Consider mild stimulation protocol or antagonist protocol
            - Recommend GnRH agonist trigger instead of hCG
            - Implement coasting strategy if E2 levels too high
            - Consider freeze-all strategy to prevent OHSS
            """)
        
        # Show input summary
        with st.expander("📋 Input Data Summary"):
            input_df = pd.DataFrame([patient_data])
            st.dataframe(input_df)
    
    # Information section
    st.markdown("---")
    st.subheader("ℹ️ About This Tool")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **Features Used**
        - Age
        - AMH (Anti-Müllerian Hormone)
        - AFC (Antral Follicle Count)
        - Number of Follicles
        - E2 Day 5 (Estradiol)
        - Cycle Number
        - Protocol Type
        """)
    
    with col2:
        st.markdown("""
        **Response Categories**
        - 🔴 **Low**: Poor ovarian response
        - 🟢 **Optimal**: Normal response
        - 🟡 **High**: Risk of OHSS
        """)
    
    with col3:
        st.markdown("""
        **Model Information**
        - Machine Learning based prediction
        - Probabilistic output
        - SHAP-based explanations
        - Calibrated probabilities
        """)
    
    st.markdown("""
    ---
    ⚠️ **Disclaimer**: This tool is for educational and research purposes only. 
    Clinical decisions should always be made by qualified healthcare professionals 
    based on comprehensive patient evaluation.
    """)


if __name__ == "__main__":
    main()
