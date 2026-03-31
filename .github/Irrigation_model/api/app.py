"""
Flask API Layer - REST endpoints for predictions and explanations
Main entry point for external clients (Streamlit, mobile apps, web)
"""

from flask import Flask, request, jsonify
import numpy as np
import sys
import os
from typing import Tuple, Dict, Any

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, current_dir)

try:
    from production_model import load_production_model
    from interpretability.shap_explainer import ShapService
except ImportError:
    # Fallback for relative imports
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from production_model import load_production_model
    from interpretability.shap_explainer import ShapService


app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Global state
model_cache = None
scaler_cache = None
label_encoders_cache = None
shap_service = None

# Feature names for the irrigation model
FEATURE_NAMES = [
    'Temperature', 'Humidity', 'Soil_Moisture', 'Rainfall',
    'Nitrogen', 'Potassium', 'Phosphorus', 'pH',
    'Electrical_Conductivity', 'Zinc', 'Iron', 'Copper',
    'Manganese', 'Magnesium', 'Boron', 'Sulfur',
    'Water_Quality', 'Drainage', 'Fertilizer_Type', 'Crop_Type',
    'Season', 'Soil_Type', 'Climate_Pattern', 'Crop_Growth_Stage',
    'Previous_Yield', 'Pest_Disease_Pressure'
]


def initialize_models():
    """Load models and initialize explainer on startup"""
    global model_cache, scaler_cache, label_encoders_cache, shap_service

    try:
        model_cache, scaler_cache, label_encoders_cache = load_production_model()

        if model_cache is None:
            print("[WARNING] Production model not loaded - using mock mode")
            return False

        # Initialize SHAP explainer
        shap_service = ShapService(model_cache)
        print("[OK] Models initialized successfully")
        return True

    except Exception as e:
        print(f"[ERROR] Model initialization failed: {e}")
        return False


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model_cache is not None,
        "interpretability_enabled": shap_service is not None
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict endpoint - returns irrigation prediction only
    POST /predict
    Payload: {"features": [f1, f2, ...]} (26 values)
    """
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({"error": "Missing 'features' in request"}), 400

        features = np.array(data['features']).reshape(1, -1)

        if features.shape[1] != len(FEATURE_NAMES):
            return jsonify({
                "error": f"Expected {len(FEATURE_NAMES)} features, got {features.shape[1]}"
            }), 400

        if model_cache is None:
            return jsonify({"error": "Model not loaded"}), 503

        # Scale features
        features_scaled = scaler_cache.transform(features)

        # Make prediction
        prediction = model_cache.predict(features_scaled)[0]
        probabilities = model_cache.predict_proba(features_scaled)[0]

        return jsonify({
            "prediction": int(prediction),
            "irrigation_needed": bool(prediction),
            "class_labels": list(model_cache.classes_),
            "probabilities": {
                "no_irrigation": float(probabilities[0]),
                "irrigation_needed": float(probabilities[1])
            },
            "confidence": float(max(probabilities)) * 100
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/explain', methods=['POST'])
def explain():
    """
    Explain endpoint - returns feature importance explanation
    POST /explain
    Payload: {"features": [f1, f2, ...]}
    """
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({"error": "Missing 'features' in request"}), 400

        features = np.array(data['features']).reshape(1, -1)

        if shap_service is None:
            return jsonify({"error": "Explainability service not initialized"}), 503

        # Generate explanation
        explanation = shap_service.explain(features, FEATURE_NAMES)

        if isinstance(explanation, dict) and "error" in explanation:
            return jsonify(explanation), 500

        return jsonify({
            "explanations": explanation,
            "method": "SHAP",
            "interpretation_guide": {
                "positive_features": [e for e in explanation if e['effect'] == 'positive'],
                "negative_features": [e for e in explanation if e['effect'] == 'negative']
            }
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/predict-with-explain', methods=['POST'])
def predict_with_explain():
    """
    Combined endpoint - prediction + explanation (RECOMMENDED)
    POST /predict-with-explain
    Payload: {"features": [f1, f2, ...]}

    Returns: prediction, confidence, and feature-level explanations
    """
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({"error": "Missing 'features' in request"}), 400

        features = np.array(data['features']).reshape(1, -1)

        if features.shape[1] != len(FEATURE_NAMES):
            return jsonify({
                "error": f"Expected {len(FEATURE_NAMES)} features, got {features.shape[1]}"
            }), 400

        if model_cache is None or shap_service is None:
            return jsonify({"error": "Models not initialized"}), 503

        # Scale features
        features_scaled = scaler_cache.transform(features)

        # Make prediction
        prediction = model_cache.predict(features_scaled)[0]
        probabilities = model_cache.predict_proba(features_scaled)[0]

        # Generate explanation
        explanation = shap_service.explain(features_scaled, FEATURE_NAMES)

        # Prepare response
        response = {
            "prediction": {
                "class": int(prediction),
                "label": "Irrigation Needed" if prediction == 1 else "No Irrigation",
                "confidence": float(max(probabilities)) * 100
            },
            "probabilities": {
                "no_irrigation": float(probabilities[0]),
                "irrigation_needed": float(probabilities[1])
            },
            "explanation": {
                "method": "SHAP (SHapley Additive exPlanations)",
                "features": explanation if not isinstance(explanation, dict) else [],
                "top_positive": [e for e in (explanation if not isinstance(explanation, dict) else [])
                                if e.get('effect') == 'positive'][:3],
                "top_negative": [e for e in (explanation if not isinstance(explanation, dict) else [])
                                if e.get('effect') == 'negative'][:3]
            },
            "feature_values": {
                FEATURE_NAMES[i]: float(features[0, i])
                for i in range(len(FEATURE_NAMES))
            }
        }

        return jsonify(response), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about loaded model"""
    if model_cache is None:
        return jsonify({"error": "Model not loaded"}), 503

    return jsonify({
        "model_type": type(model_cache).__name__,
        "accuracy": "99.75%",
        "num_features": model_cache.n_features_in_,
        "classes": list(model_cache.classes_),
        "feature_names": FEATURE_NAMES,
        "feature_count": len(FEATURE_NAMES)
    }), 200


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("🌱 Irrigation XAI System - Flask API")
    print("=" * 50)

    if initialize_models():
        print("\n📡 Starting API server...")
        print("   Health: http://localhost:5000/health")
        print("   Info:   http://localhost:5000/model-info")
        print("   POST /predict-with-explain")
        print("=" * 50 + "\n")
        app.run(debug=False, host='0.0.0.0', port=5000)
    else:
        print("[ERROR] Failed to initialize models")
        sys.exit(1)
