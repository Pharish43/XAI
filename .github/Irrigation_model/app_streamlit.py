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
    value="http://localhost:5000",
    help="Flask API endpoint URL"
)

# Feature names (must match API)
FEATURE_NAMES = [
    'Temperature', 'Humidity', 'Soil_Moisture', 'Rainfall',
    'Nitrogen', 'Potassium', 'Phosphorus', 'pH',
    'Electrical_Conductivity', 'Zinc', 'Iron', 'Copper',
    'Manganese', 'Magnesium', 'Boron', 'Sulfur',
    'Water_Quality', 'Drainage', 'Fertilizer_Type', 'Crop_Type',
    'Season', 'Soil_Type', 'Climate_Pattern', 'Crop_Growth_Stage',
    'Previous_Yield', 'Pest_Disease_Pressure'
]

# Feature ranges for input validation
FEATURE_RANGES = {
    'Temperature': (10, 40),
    'Humidity': (20, 100),
    'Soil_Moisture': (10, 100),
    'Rainfall': (0, 500),
    'Nitrogen': (0, 300),
    'Potassium': (0, 250),
    'Phosphorus': (0, 200),
    'pH': (4.5, 8.5),
    'Electrical_Conductivity': (0, 3),
    'Zinc': (0, 15),
    'Iron': (0, 300),
    'Copper': (0, 5),
    'Manganese': (0, 30),
    'Magnesium': (0, 200),
    'Boron': (0, 5),
    'Sulfur': (0, 300),
    'Water_Quality': (1, 10),
    'Drainage': (1, 10),
    'Fertilizer_Type': (0, 5),
    'Crop_Type': (0, 10),
    'Season': (0, 3),
    'Soil_Type': (0, 5),
    'Climate_Pattern': (0, 4),
    'Crop_Growth_Stage': (0, 5),
    'Previous_Yield': (0, 100),
    'Pest_Disease_Pressure': (0, 10)
}


def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def get_prediction_with_explanation(features: List[float]) -> Dict[str, Any]:
    """Call API for prediction and explanation"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict-with-explain",
            json={"features": features},
            timeout=10
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure Flask server is running.")
        return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None


def display_prediction(result: Dict[str, Any]):
    """Display prediction results"""
    if not result or "error" in result:
        st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
        return

    # Prediction section
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🎯 Prediction",
            result['prediction']['label'],
            delta=f"{result['prediction']['confidence']:.1f}% confidence"
        )

    with col2:
        st.metric(
            "💧 Irrigation Needed",
            f"{result['probabilities']['irrigation_needed']*100:.1f}%"
        )

    with col3:
        st.metric(
            "🛑 No Irrigation",
            f"{result['probabilities']['no_irrigation']*100:.1f}%"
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


def display_explanation(result: Dict[str, Any]):
    """Display feature-level explanations (SHAP)"""
    if "explanation" not in result or not result["explanation"]["features"]:
        st.warning("No explanation available")
        return

    st.subheader("📊 Feature Importance (SHAP Explanation)")

    features = result["explanation"]["features"]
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
        st.markdown("### ✅ Positive Factors")
        top_positive = result["explanation"]["top_positive"]
        if top_positive:
            for feature in top_positive:
                st.markdown(f"**{feature['feature']}**: "
                           f"<span class='feature-positive'>+{feature['impact']:.4f}</span>",
                           unsafe_allow_html=True)
        else:
            st.info("No positive factors")

    with col2:
        st.markdown("### ❌ Negative Factors")
        top_negative = result["explanation"]["top_negative"]
        if top_negative:
            for feature in top_negative:
                st.markdown(f"**{feature['feature']}**: "
                           f"<span class='feature-negative'>{feature['impact']:.4f}</span>",
                           unsafe_allow_html=True)
        else:
            st.info("No negative factors")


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
        st.error("⚠️ API is not running. Start the Flask server with: python api/app.py")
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
                25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2,
                15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3
            ],
            "Dry Season": [
                32, 35, 25, 10, 80, 60, 40, 7.5, 0.8, 4, 80, 1,
                8, 50, 1.5, 100, 4, 3, 1, 2, 1, 1, 3, 2, 45, 5
            ],
            "Heavy Rain": [
                22, 85, 95, 300, 200, 150, 100, 6.8, 2.2, 12, 200, 3,
                20, 150, 4, 250, 9, 7, 3, 7, 3, 4, 1, 4, 85, 2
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
