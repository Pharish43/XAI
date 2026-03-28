"""
Flask API for Irrigation Prediction with Explainability
Provides endpoints for prediction, explanation, and combined predict-with-explain
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from production_model import load_production_model
from interpretability.shap_explainer import ShapService


class IrrigationAPI:
    def __init__(self):
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for frontend integration
        
        # Load model and initialize explainer
        self.model, self.scaler, self.encoders = load_production_model()
        self.shap_service = None
        self.feature_names = None
        
        self._initialize_explainer()
        self._register_routes()
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer with background data"""
        try:
            # Feature names (26 features as per model)
            self.feature_names = [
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
            
            # Create background data (using small sample for SHAP)
            background_data = np.random.randn(100, len(self.feature_names))
            
            if self.model:
                self.shap_service = ShapService(
                    self.model,
                    background_data,
                    self.feature_names
                )
                print("[OK] SHAP explainer initialized successfully")
            else:
                print("[WARNING] Model not loaded, SHAP service unavailable")
        except Exception as e:
            print(f"[WARNING] SHAP initialization failed: {e}")
    
    def _register_routes(self):
        """Register API endpoints"""
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint"""
            return jsonify({
                "status": "healthy",
                "model_loaded": self.model is not None,
                "explainer_ready": self.shap_service is not None
            }), 200
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """
            Endpoint: POST /predict
            Makes prediction without explanation
            
            Request body:
            {
                "features": [list of 26 float values]
            }
            """
            try:
                data = request.json
                if not data or 'features' not in data:
                    return jsonify({"error": "Missing 'features' in request"}), 400
                
                features = np.array(data['features']).reshape(1, -1)
                
                # Validate feature count
                if features.shape[1] != len(self.feature_names):
                    return jsonify({
                        "error": f"Expected {len(self.feature_names)} features, got {features.shape[1]}"
                    }), 400
                
                # Scale features
                features_scaled = self.scaler.transform(features)
                
                # Make prediction
                prediction = self.model.predict(features_scaled)[0]
                probabilities = self.model.predict_proba(features_scaled)[0]
                
                return jsonify({
                    "prediction": int(prediction),
                    "prediction_label": "Irrigation Needed" if prediction == 1 else "No Irrigation",
                    "confidence": float(max(probabilities)),
                    "probability_no_irrigation": float(probabilities[0]),
                    "probability_irrigation_needed": float(probabilities[1])
                }), 200
            
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/explain', methods=['POST'])
        def explain():
            """
            Endpoint: POST /explain
            Provides explanation without prediction (requires prediction in body)
            
            Request body:
            {
                "features": [list of 26 float values],
                "prediction": 0 or 1
            }
            """
            try:
                data = request.json
                if not data or 'features' not in data:
                    return jsonify({"error": "Missing 'features' in request"}), 400
                
                if not self.shap_service:
                    return jsonify({"error": "Explainer not available"}), 503
                
                features = np.array(data['features']).reshape(1, -1)
                
                # Validate feature count
                if features.shape[1] != len(self.feature_names):
                    return jsonify({
                        "error": f"Expected {len(self.feature_names)} features, got {features.shape[1]}"
                    }), 400
                
                # Scale features
                features_scaled = self.scaler.transform(features)
                
                # Get explanation
                explanation = self.shap_service.explain_prediction(features_scaled)
                
                return jsonify(explanation), 200
            
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/predict-with-explain', methods=['POST'])
        def predict_with_explain():
            """
            Endpoint: POST /predict-with-explain
            Provides both prediction AND explanation (RECOMMENDED)
            
            Request body:
            {
                "features": [list of 26 float values]
            }
            """
            try:
                data = request.json
                if not data or 'features' not in data:
                    return jsonify({"error": "Missing 'features' in request"}), 400
                
                features = np.array(data['features']).reshape(1, -1)
                
                # Validate feature count
                if features.shape[1] != len(self.feature_names):
                    return jsonify({
                        "error": f"Expected {len(self.feature_names)} features, got {features.shape[1]}"
                    }), 400
                
                # Scale features
                features_scaled = self.scaler.transform(features)
                
                # Make prediction
                prediction = self.model.predict(features_scaled)[0]
                probabilities = self.model.predict_proba(features_scaled)[0]
                
                # Get explanation
                explanation = None
                if self.shap_service:
                    explanation = self.shap_service.explain_prediction(features_scaled)
                
                return jsonify({
                    "prediction": int(prediction),
                    "prediction_label": "Irrigation Needed" if prediction == 1 else "No Irrigation",
                    "confidence": float(max(probabilities)),
                    "probability_no_irrigation": float(probabilities[0]),
                    "probability_irrigation_needed": float(probabilities[1]),
                    "explanation": explanation,
                    "feature_names": self.feature_names
                }), 200
            
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/feature-importance', methods=['GET'])
        def feature_importance():
            """
            Endpoint: GET /feature-importance
            Returns overall feature importance scores
            """
            try:
                if not self.shap_service:
                    return jsonify({"error": "Explainer not available"}), 503
                
                # Use background data for importance calculation
                background_scaled = self.scaler.transform(
                    np.random.randn(100, len(self.feature_names))
                )
                importance = self.shap_service.get_feature_importance(background_scaled)
                
                return jsonify({"feature_importance": importance}), 200
            
            except Exception as e:
                return jsonify({"error": str(e)}), 500
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Start the Flask server"""
        self.app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    api = IrrigationAPI()
    print("="*70)
    print("IRRIGATION PREDICTION API")
    print("="*70)
    print("\nAvailable Endpoints:")
    print("  GET  /health               - Health check")
    print("  POST /predict              - Prediction only")
    print("  POST /explain              - Explanation only")
    print("  POST /predict-with-explain - Prediction + Explanation ✨")
    print("  GET  /feature-importance   - Feature importance scores")
    print("\n" + "="*70)
    print("Starting server on http://0.0.0.0:5000")
    print("="*70 + "\n")
    
    api.run(debug=True)
