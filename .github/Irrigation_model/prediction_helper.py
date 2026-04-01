"""
Python Helper Script for PHP API
Handles ML model inference and SHAP explanations
PHP calls this script via subprocess and gets JSON responses
Works with simplified 6-feature input model
"""

import json
import sys
import numpy as np
from typing import Dict, Any
from production_model import load_production_model
from interpretability.shap_explainer import ShapService


# 6-Feature Model Input (User-facing)
# But internally, the model was trained with 3 features
# So we map 6 features to 3 model features
def map_input_to_model_features(input_data: Dict[str, Any]) -> np.ndarray:
    """
    Map user-facing 6 features to the 3 features used by the model

    Args:
        input_data: Dictionary with keys 'soil_moisture', 'temperature', 'humidity',
                    'wind_speed', 'sunlight', 'precipitation'

    Returns:
        NumPy array with 3 features for model input
    """
    
    try:
        # Extract user-facing features
        soil_moisture = float(input_data.get('soil_moisture', 0))
        temperature = float(input_data.get('temperature', 0))
        humidity = float(input_data.get('humidity', 0))
        wind_speed = float(input_data.get('wind_speed', 0))
        sunlight = float(input_data.get('sunlight', 0))
        precipitation = float(input_data.get('precipitation', 0))

        # Map to model features (example mapping)
        feature1 = soil_moisture * 0.5 + humidity * 0.3 - wind_speed * 0.2
        feature2 = temperature * 0.4 + sunlight * 0.4 - precipitation * 0.2
        feature3 = soil_moisture * 0.2 + temperature * 0.3 + humidity * 0.5

        return np.array([[feature1, feature2, feature3]])
    except Exception as e:
        print(f"[ERROR] Failed to map input features: {e}")
        return np.zeros((1, 3))
    
def predict_and_explain(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict irrigation need and provide SHAP explanations

    Args:
        input_data: Dictionary with user-facing features

    Returns:
        Dictionary with prediction and SHAP values
    """
    try:
        # Load model and SHAP explainer
        model = load_production_model()
        shap_explainer = ShapService(model)

        # Map input to model features
        model_input = map_input_to_model_features(input_data)

        # Get prediction
        prediction = model.predict(model_input)[0]

        # Get SHAP values
        shap_values = shap_explainer.get_shap_values(model_input)

        return {
            "prediction": float(prediction),
            "shap_values": shap_values.tolist()  # Convert to list for JSON serialization
        }
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return {
            "error": "Prediction failed",
            "details": str(e)
        }
   