"""
Streamlit Client Application - Interactive XAI UI
Provides visual interface for predictions and explanations
"""

import streamlit as st
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any


# Page config
st.set_page_config(
    page_title="🌱 Irrigation XAI System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2ecc71;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .feature-positive {
        color: #27ae60;
        font-weight: bold;
    }
    .feature-negative {
        color: #e74c3c;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("# 🌱 Irrigation XAI System")
st.markdown("**End-to-End Explainable AI for Smart Irrigation**")
st.divider()

# API Configuration
API_BASE_URL = st.sidebar.text_input(
    "API Base URL",
    value="http://localhost:8000",
    help="PHP API endpoint URL"
)

# Feature names (must match API) - 6 features only
FEATURE_NAMES = [
    'Soil_pH',
    'Soil_Moisture',
    'Temperature',
    'Humidity',
    'Rainfall_mm',
    'Sunlight_Hours'
]

# Feature ranges for input validation
FEATURE_RANGES = {
    'Soil_pH': (4.5, 8.5),
    'Soil_Moisture': (10, 100),
    'Temperature': (10, 40),
    'Humidity': (20, 100),
    'Rainfall_mm': (0, 500),
    'Sunlight_Hours': (0, 24)
}


def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/api/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def get_prediction_with_explanation(features: List[float]) -> Dict[str, Any]:
    """Call API for prediction and explanation"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/api/predict-with-explain",
            json={"features": features},
            timeout=30
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Make sure API server is running.")
        return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None


def display_prediction(result: Dict[str, Any]):
    """Display prediction results"""
    if not result or "error" in result:
        st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        return

    # Handle both response formats
    if "success" in result and not result.get("success"):
        st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        return

    try:
        # Prediction section
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "🎯 Prediction",
                result['prediction']['label'],
                delta=f"{result['prediction']['confidence']:.1f}% confidence"
            )

        with col2:
            # Handle both key naming conventions
            water_prob = result['probabilities'].get('water_needed') or result['probabilities'].get('irrigation_needed')
            st.metric(
                "💧 Water Needed",
                f"{water_prob*100:.1f}%"
            )

        with col3:
            no_water_prob = result['probabilities'].get('no_water') or result['probabilities'].get('no_irrigation')
            st.metric(
                "🛑 No Water Needed",
                f"{no_water_prob*100:.1f}%"
            )

        # Confidence gauge
        fig_gauge = go.Figure(data=[
            go.Indicator(
                mode="gauge+number+delta",
                value=result['prediction']['confidence'],
                title={'text': "Confidence Score"},
                delta={'reference': 80},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "#ffe6e6"},
                        {'range': [50, 80], 'color': "#ffffcc"},
                        {'range': [80, 100], 'color': "#ccffcc"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            )
        ])
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
    except KeyError as e:
        st.error(f"Response format error: Missing key {str(e)}")
        st.json(result)


def display_explanation(result: Dict[str, Any]):
    """Display feature-level explanations (SHAP)"""
    if "explanation" not in result:
        st.info("No explanation available for this prediction")
        return

    explanation_data = result.get("explanation", {})
    features = explanation_data.get("features", [])

    if not features:
        st.info("Feature explanation not yet generated (SHAP computation in progress)")
        return

    st.subheader("📊 Feature Importance (SHAP Explanation)")

    try:
        df_features = pd.DataFrame(features)

        # Sort by magnitude
        df_features['magnitude'] = df_features['impact'].abs()
        df_features = df_features.sort_values('magnitude', ascending=True)

        # Feature bar chart
        fig = go.Figure()

        fig.add_trace(go.Bar(
            y=df_features['feature'],
            x=df_features['impact'],
            orientation='h',
            marker=dict(
                color=df_features['impact'],
                colorscale='RdYlGn',
                cmid=0
            ),
            text=df_features['impact'].apply(lambda x: f'{x:.3f}'),
            textposition='outside'
        ))

        fig.update_layout(
            title="Feature Impact on Prediction (SHAP Values)",
            xaxis_title="Impact Value",
            yaxis_title="Features",
            height=600,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

        # Top positive and negative
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Positive Factors")
            top_positive = explanation_data.get("top_positive", [])
            if top_positive:
                for feature in top_positive:
                    st.markdown(f"**{feature['feature']}**: +{feature['impact']:.4f}", unsafe_allow_html=True)
            else:
                st.info("No positive factors")

        with col2:
            st.markdown("### Negative Factors")
            top_negative = explanation_data.get("top_negative", [])
            if top_negative:
                for feature in top_negative:
                    st.markdown(f"**{feature['feature']}**: {feature['impact']:.4f}", unsafe_allow_html=True)
            else:
                st.info("No negative factors")

    except Exception as e:
        st.error(f"Error displaying explanation: {str(e)}")


def display_interactive_analysis(features: List[float]):
    """Interactive analysis for what-if scenarios"""
    st.subheader("🔄 Interactive Analysis")

    st.markdown("**Modify features to see how predictions change:**")

    # Feature adjustment sliders
    col1, col2 = st.columns(2)

    modified_features = features.copy()

    with col1:
        for i in range(0, len(FEATURE_NAMES), 2):
            feature_name = FEATURE_NAMES[i]
            min_val, max_val = FEATURE_RANGES.get(feature_name, (0, 100))
            modified_features[i] = st.slider(
                f"{feature_name} ({min_val}-{max_val})",
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(features[i]),
                step=0.1,
                key=f"slider_{i}"
            )

    with col2:
        for i in range(1, len(FEATURE_NAMES), 2):
            feature_name = FEATURE_NAMES[i]
            min_val, max_val = FEATURE_RANGES.get(feature_name, (0, 100))
            modified_features[i] = st.slider(
                f"{feature_name} ({min_val}-{max_val})",
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(features[i]),
                step=0.1,
                key=f"slider_{i}"
            )

    if modified_features != features:
        st.divider()
        st.markdown("**Modified Prediction:**")

        result = get_prediction_with_explanation(modified_features)
        if result:
            display_prediction(result)
            display_explanation(result)


# Main app logic
def main():
    # Check API health
    if not check_api_health():
        st.error("⚠️ API is not running. Start the API server with:\n\npython api_server.py")
        st.stop()

    st.success("✅ API is connected")

    # Sidebar: Input mode
    st.sidebar.markdown("## 📥 Input Mode")
    input_mode = st.sidebar.radio(
        "How would you like to input features?",
        options=["Manual Input", "Sample Data", "Random Values"]
    )

    features = None

    if input_mode == "Manual Input":
        st.subheader("📋 Sensor Input / Manual Configuration")

        col1, col2 = st.columns(2)
        features = []

        with col1:
            for i in range(0, len(FEATURE_NAMES), 2):
                feature_name = FEATURE_NAMES[i]
                min_val, max_val = FEATURE_RANGES.get(feature_name, (0, 100))
                value = st.number_input(
                    f"{feature_name}",
                    min_value=float(min_val),
                    max_value=float(max_val),
                    value=(min_val + max_val) / 2,
                    step=0.1
                )
                features.append(value)

        with col2:
            for i in range(1, len(FEATURE_NAMES), 2):
                feature_name = FEATURE_NAMES[i]
                min_val, max_val = FEATURE_RANGES.get(feature_name, (0, 100))
                value = st.number_input(
                    f"{feature_name}",
                    min_value=float(min_val),
                    max_value=float(max_val),
                    value=(min_val + max_val) / 2,
                    step=0.1
                )
                features.append(value)

    elif input_mode == "Sample Data":
        st.subheader("📊 Sample Dataset")

        sample_data = {
            "Optimal Conditions": [
                7.0,     # Soil_pH
                70,      # Soil_Moisture
                25,      # Temperature
                65,      # Humidity
                100,     # Rainfall_mm
                8        # Sunlight_Hours
            ],
            "Dry Season": [
                7.5,     # Soil_pH
                25,      # Soil_Moisture
                32,      # Temperature
                35,      # Humidity
                10,      # Rainfall_mm
                10       # Sunlight_Hours
            ],
            "Heavy Rain": [
                6.8,     # Soil_pH
                95,      # Soil_Moisture
                22,      # Temperature
                85,      # Humidity
                300,     # Rainfall_mm
                4        # Sunlight_Hours
            ]
        }

        selected_sample = st.selectbox("Choose sample scenario", list(sample_data.keys()))
        features = sample_data[selected_sample]

    elif input_mode == "Random Values":
        st.subheader("🎲 Random Feature Generation")

        if st.button("Generate Random Features"):
            features = []
            for feature_name in FEATURE_NAMES:
                min_val, max_val = FEATURE_RANGES.get(feature_name, (0, 100))
                features.append(np.random.uniform(min_val, max_val))

    # Prediction
    if features and st.button("🚀 Predict & Explain", key="predict_button"):
        st.divider()

        with st.spinner("Getting prediction and explanation..."):
            result = get_prediction_with_explanation(features)

        if result:
            st.success("✅ Prediction generated successfully!")

            # Tabs for different views
            tab1, tab2, tab3 = st.tabs(["Prediction", "Explanation", "Interactive"])

            with tab1:
                display_prediction(result)

            with tab2:
                display_explanation(result)

            with tab3:
                display_interactive_analysis(features)


if __name__ == "__main__":
    main()
