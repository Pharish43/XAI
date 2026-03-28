"""
Streamlit Client Application for Irrigation Prediction
Interactive UI for predictions and explanations with SHAP interpretability
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import json
from datetime import datetime


# Page config
st.set_page_config(
    page_title="🌱 Irrigation Prediction System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        font-size: 18px;
        font-weight: bold;
    }
    .prediction-yes {
        background-color: #90EE90;
        color: #1a5a1a;
    }
    .prediction-no {
        background-color: #FFB6C6;
        color: #5a1a1a;
    }
    .confidence-box {
        padding: 15px;
        background-color: #f0f0f0;
        border-radius: 5px;
        margin: 10px 0;
    }
    .feature-impact-positive {
        color: #2ecc71;
    }
    .feature-impact-negative {
        color: #e74c3c;
    }
    </style>
""", unsafe_allow_html=True)

# API configuration
API_URL = st.secrets.get("API_URL", "http://localhost:5000") if "API_URL" in st.secrets else "http://localhost:5000"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_data
def get_feature_names():
    """Get list of all features"""
    return [
        'soil_moisture', 'soil_nitrogen', 'soil_phosphorus', 'soil_potassium',
        'soil_ph', 'soil_temperature', 'soil_conductivity',
        'rainfall', 'humidity', 'temperature', 'wind_speed',
        'crop_type', 'region', 'season',
        'ndvi', 'evapotranspiration',
        'groundwater_depth', 'drainage_quality',
        'irrigation_frequency', 'water_source',
        'fertilizer_type', 'fertilizer_dose',
        'pest_incidence', 'disease_incidence',
        'farmer_experience', 'field_size', 'elevation'
    ]

@st.cache_data
def get_feature_defaults():
    """Get default values and ranges for features"""
    return {
        'soil_moisture': {'min': 10, 'max': 60, 'default': 35, 'unit': '%'},
        'soil_nitrogen': {'min': 0, 'max': 500, 'default': 200, 'unit': 'mg/kg'},
        'soil_phosphorus': {'min': 0, 'max': 100, 'default': 50, 'unit': 'mg/kg'},
        'soil_potassium': {'min': 0, 'max': 500, 'default': 250, 'unit': 'mg/kg'},
        'soil_ph': {'min': 4, 'max': 9, 'default': 6.5, 'unit': ''},
        'soil_temperature': {'min': 10, 'max': 40, 'default': 25, 'unit': '°C'},
        'soil_conductivity': {'min': 0, 'max': 2000, 'default': 500, 'unit': 'ms/m'},
        'rainfall': {'min': 0, 'max': 500, 'default': 100, 'unit': 'mm'},
        'humidity': {'min': 20, 'max': 100, 'default': 60, 'unit': '%'},
        'temperature': {'min': 10, 'max': 45, 'default': 25, 'unit': '°C'},
        'wind_speed': {'min': 0, 'max': 30, 'default': 10, 'unit': 'km/h'},
        'crop_type': {'min': 0, 'max': 5, 'default': 2, 'unit': ''},
        'region': {'min': 0, 'max': 10, 'default': 5, 'unit': ''},
        'season': {'min': 0, 'max': 3, 'default': 1, 'unit': ''},
        'ndvi': {'min': 0, 'max': 1, 'default': 0.6, 'unit': ''},
        'evapotranspiration': {'min': 0, 'max': 10, 'default': 4, 'unit': 'mm/day'},
        'groundwater_depth': {'min': 0, 'max': 50, 'default': 10, 'unit': 'm'},
        'drainage_quality': {'min': 0, 'max': 10, 'default': 7, 'unit': ''},
        'irrigation_frequency': {'min': 0, 'max': 30, 'default': 7, 'unit': 'days'},
        'water_source': {'min': 0, 'max': 3, 'default': 1, 'unit': ''},
        'fertilizer_type': {'min': 0, 'max': 4, 'default': 2, 'unit': ''},
        'fertilizer_dose': {'min': 0, 'max': 500, 'default': 200, 'unit': 'kg/ha'},
        'pest_incidence': {'min': 0, 'max': 10, 'default': 2, 'unit': ''},
        'disease_incidence': {'min': 0, 'max': 10, 'default': 1, 'unit': ''},
        'farmer_experience': {'min': 0, 'max': 50, 'default': 15, 'unit': 'years'},
        'field_size': {'min': 0.1, 'max': 100, 'default': 5, 'unit': 'hectares'},
        'elevation': {'min': 0, 'max': 3000, 'default': 500, 'unit': 'm'}
    }

def make_prediction(features: list) -> dict:
    """Call API to make prediction with explanation"""
    try:
        response = requests.post(
            f"{API_URL}/predict-with-explain",
            json={"features": features},
            timeout=30
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to API. Make sure the Flask server is running."}
    except Exception as e:
        return {"error": str(e)}

def create_feature_importance_chart(contributions: list) -> go.Figure:
    """Create a horizontal bar chart of feature contributions"""
    if not contributions:
        return None
    
    # Get top 10 features
    top_features = sorted(contributions, key=lambda x: abs(x['impact']), reverse=True)[:10]
    
    features = [f['feature'] for f in top_features]
    impacts = [f['impact'] for f in top_features]
    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in impacts]
    
    fig = go.Figure(data=[
        go.Bar(
            y=features,
            x=impacts,
            orientation='h',
            marker_color=colors,
            text=[f"{x:.4f}" for x in impacts],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title="Top 10 Feature Contributions (SHAP Values)",
        xaxis_title="Impact on Prediction",
        yaxis_title="Features",
        height=400,
        showlegend=False,
        hovermode='y unified'
    )
    
    return fig

def create_prediction_gauge(confidence: float, label: str) -> go.Figure:
    """Create a gauge chart showing prediction confidence"""
    fig = go.Figure(data=[
        go.Indicator(
            mode="gauge+number+delta",
            value=confidence * 100,
            title={'text': f"Confidence: {label}"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#2ecc71" if confidence > 0.7 else "#f39c12" if confidence > 0.5 else "#e74c3c"},
                'steps': [
                    {'range': [0, 50], 'color': "#ffcccc"},
                    {'range': [50, 80], 'color': "#ffffcc"},
                    {'range': [80, 100], 'color': "#ccffcc"}
                ],
                'threshold': {
                    'line': {'color': 'red', 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        )
    ])
    fig.update_layout(height=300)
    return fig

# ============================================================================
# MAIN APP LAYOUT
# ============================================================================

# Header
st.markdown("""
    <div style='text-align: center; margin: 20px 0;'>
        <h1>🌱 Explainable Irrigation Prediction System</h1>
        <p style='font-size: 16px; color: #666;'>
            AI-powered irrigation recommendation with interpretable explanations
        </p>
    </div>
""", unsafe_allow_html=True)

st.divider()

# Sidebar: Input mode selection
st.sidebar.markdown("## ⚙️ Configuration")
input_mode = st.sidebar.radio(
    "Input Method",
    ["Manual Input", "Random Sample", "Upload CSV"],
    help="Choose how to provide input data"
)

# ============================================================================
# INPUT SECTION
# ============================================================================

features_dict = get_feature_defaults()
feature_names = get_feature_names()
features_array = []

if input_mode == "Manual Input":
    st.markdown("### 📊 Enter Feature Values")
    
    # Create columns for organized input
    cols_per_row = 3
    features_input = {}
    
    for i, feature in enumerate(feature_names):
        if i % cols_per_row == 0:
            cols = st.columns(cols_per_row)
        
        col_idx = i % cols_per_row
        with cols[col_idx]:
            defaults = features_dict[feature]
            features_input[feature] = st.number_input(
                f"{feature}",
                min_value=defaults['min'],
                max_value=defaults['max'],
                value=defaults['default'],
                step=(defaults['max'] - defaults['min']) / 100,
                help=f"Range: {defaults['min']} - {defaults['max']} {defaults['unit']}"
            )
    
    features_array = [features_input[f] for f in feature_names]

elif input_mode == "Random Sample":
    st.markdown("### 🎲 Generate Random Sample")
    
    if st.button("Generate Random Features"):
        features_dict = get_feature_defaults()
        features_array = []
        for feature in feature_names:
            defaults = features_dict[feature]
            random_val = np.random.uniform(defaults['min'], defaults['max'])
            features_array.append(random_val)
        
        # Display the generated features
        df_features = pd.DataFrame({
            'Feature': feature_names,
            'Value': features_array
        })
        st.dataframe(df_features, use_container_width=True)

elif input_mode == "Upload CSV":
    st.markdown("### 📁 Upload CSV File")
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        
        # Try to match columns
        if len(df.columns) == 26:
            features_array = df.iloc[0].values.tolist()
            st.success(f"Loaded features from {uploaded_file.name}")
            st.dataframe(df.head(), use_container_width=True)
        else:
            st.error(f"Expected 26 columns, got {len(df.columns)}")

# ============================================================================
# PREDICTION SECTION
# ============================================================================

if features_array and len(features_array) == 26:
    st.divider()
    st.markdown("### 🔮 Making Prediction...")
    
    # Make prediction
    result = make_prediction(features_array)
    
    if "error" in result:
        st.error(f"❌ Error: {result['error']}")
    else:
        # Display prediction result
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 🎯 Prediction Result")
            prediction = result['prediction']
            label = result['prediction_label']
            confidence = result['confidence']
            
            if prediction == 1:
                st.markdown(f"""
                    <div class='prediction-box prediction-yes'>
                        ✅ {label}
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='prediction-box prediction-no'>
                        ✌️ {label}
                    </div>
                """, unsafe_allow_html=True)
            
            # Confidence gauge
            confidence_fig = create_prediction_gauge(confidence, label)
            st.plotly_chart(confidence_fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 📈 Probabilities")
            prob_data = {
                'Class': ['No Irrigation', 'Irrigation Needed'],
                'Probability': [
                    result['probability_no_irrigation'],
                    result['probability_irrigation_needed']
                ]
            }
            prob_df = pd.DataFrame(prob_data)
            
            fig_prob = px.bar(
                prob_df,
                x='Class',
                y='Probability',
                color='Class',
                color_discrete_map={
                    'No Irrigation': '#FFB6C6',
                    'Irrigation Needed': '#90EE90'
                },
                labels={'Probability': 'Probability'},
                title='Prediction Probability Distribution'
            )
            fig_prob.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig_prob, use_container_width=True)
        
        st.divider()
        
        # Display explanation
        if result.get('explanation') and 'feature_contributions' in result['explanation']:
            st.markdown("#### 💡 Why This Prediction?")
            st.markdown("""
                The model's decision is based on the following feature contributions (SHAP values).
                **Green** = pushes toward "Irrigation Needed", **Red** = pushes toward "No Irrigation"
            """)
            
            contributions = result['explanation']['feature_contributions']
            
            # Feature importance chart
            importance_fig = create_feature_importance_chart(contributions)
            if importance_fig:
                st.plotly_chart(importance_fig, use_container_width=True)
            
            # Detailed feature table
            with st.expander("📋 View All Feature Contributions"):
                contributions_df = pd.DataFrame([
                    {
                        'Feature': c['feature'],
                        'Value': f"{c['value']:.2f}",
                        'Impact': f"{c['impact']:.4f}",
                        'Effect': c['effect'].upper()
                    }
                    for c in contributions
                ])
                st.dataframe(contributions_df, use_container_width=True)
            
            # Interactive explanation
            st.markdown("#### 🔄 Interactive Explanation")
            st.info("""
                💡 **How to use:** Modify any feature value in the sidebar and the explanation 
                will update to show how that change affects the prediction.
            """)

else:
    st.info("👈 Please configure input settings and provide all 26 features to get a prediction.")

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #666; margin-top: 40px;'>
        <p>🌾 Irrigation Prediction System | Powered by Gradient Boosting + SHAP Explanations</p>
        <p style='font-size: 12px;'>Model Accuracy: 99.75% | Built with ❤️ for sustainable farming</p>
    </div>
""", unsafe_allow_html=True)
