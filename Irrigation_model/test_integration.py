"""
Integration Test Suite for Irrigation Prediction System
Tests the full pipeline: Model Loading → Prediction → Explanation
"""

import sys
import os
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from production_model import load_production_model
from interpretability.shap_explainer import ShapService


def test_model_loading():
    """Test 1: Verify model and components load correctly"""
    print("\n" + "="*70)
    print("TEST 1: Model Loading")
    print("="*70)
    
    model, scaler, encoders = load_production_model()
    
    if model is None:
        print("❌ FAILED: Model not loaded")
        return False
    
    print(f"✅ Model loaded: {type(model).__name__}")
    print(f"✅ Scaler loaded: {type(scaler).__name__}")
    print(f"✅ Encoders loaded: {len(encoders)} categorical encoders")
    print(f"   - Expected features: {model.n_features_in_}")
    print(f"   - Output classes: {model.classes_}")
    print(f"   - Estimators: {model.n_estimators_}")
    
    return True


def test_prediction():
    """Test 2: Verify prediction functionality"""
    print("\n" + "="*70)
    print("TEST 2: Prediction")
    print("="*70)
    
    model, scaler, encoders = load_production_model()
    
    if model is None:
        print("❌ FAILED: Model not loaded")
        return False
    
    # Create sample features (26 total)
    features = np.array([[
        35,      # soil_moisture
        200,     # soil_nitrogen
        50,      # soil_phosphorus
        250,     # soil_potassium
        6.5,     # soil_ph
        25,      # soil_temperature
        500,     # soil_conductivity
        100,     # rainfall
        60,      # humidity
        25,      # temperature
        10,      # wind_speed
        2, 5, 1, # crop_type, region, season
        0.6,     # ndvi
        4,       # evapotranspiration
        10,      # groundwater_depth
        7,       # drainage_quality
        7,       # irrigation_frequency
        1, 2,    # water_source, fertilizer_type
        200,     # fertilizer_dose
        2, 1,    # pest_incidence, disease_incidence
        15, 5, 500  # farmer_experience, field_size, elevation
    ]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)
    probabilities = model.predict_proba(features_scaled)
    
    print(f"✅ Prediction made successfully")
    print(f"   - Input features: {features.shape[1]}")
    print(f"   - Prediction: {prediction[0]} ({'Irrigation Needed' if prediction[0] == 1 else 'No Irrigation'})")
    print(f"   - Confidence: {max(probabilities[0])*100:.2f}%")
    print(f"   - Class 0 probability: {probabilities[0][0]:.4f}")
    print(f"   - Class 1 probability: {probabilities[0][1]:.4f}")
    
    return features_scaled, features


def test_shap_explanation(features_scaled, features_original):
    """Test 3: Verify SHAP explanation functionality"""
    print("\n" + "="*70)
    print("TEST 3: SHAP Explanation")
    print("="*70)
    
    model, _, _ = load_production_model()
    
    if model is None:
        print("❌ FAILED: Model not loaded")
        return False
    
    # Initialize SHAP explainer
    feature_names = [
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
    
    try:
        print("⏳ Initializing SHAP explainer (may take a moment)...")
        background_data = np.random.randn(100, len(feature_names))
        shap_service = ShapService(model, background_data, feature_names)
        print("✅ SHAP explainer initialized")
        
        # Get explanation
        explanation = shap_service.explain_prediction(features_scaled)
        
        if 'error' in explanation:
            print(f"❌ Explanation failed: {explanation['error']}")
            return False
        
        print("✅ Explanation generated successfully")
        print(f"   - Prediction: {explanation['prediction_label']}")
        print(f"   - Confidence: {explanation['confidence']*100:.2f}%")
        print(f"\n   Top 5 Contributing Features:")
        
        for i, contrib in enumerate(explanation['feature_contributions'][:5], 1):
            impact_dir = "📈" if contrib['effect'] == 'positive' else "📉"
            print(f"   {i}. {contrib['feature']:25s} → {contrib['impact']:+.6f} {impact_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ SHAP initialization failed: {e}")
        print("   Make sure SHAP is installed: pip install shap")
        return False


def test_feature_importance():
    """Test 4: Verify feature importance calculation"""
    print("\n" + "="*70)
    print("TEST 4: Feature Importance")
    print("="*70)
    
    model, scaler, _ = load_production_model()
    
    if model is None:
        print("❌ FAILED: Model not loaded")
        return False
    
    feature_names = [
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
    
    try:
        background_data = np.random.randn(100, len(feature_names))
        shap_service = ShapService(model, background_data, feature_names)
        background_scaled = scaler.transform(background_data)
        
        importance = shap_service.get_feature_importance(background_scaled)
        
        if not importance:
            print("❌ FAILED: Feature importance calculation failed")
            return False
        
        print("✅ Feature importance calculated successfully")
        print(f"\n   Top 5 Most Important Features:")
        for i, (feature, score) in enumerate(list(importance.items())[:5], 1):
            print(f"   {i}. {feature:25s} → {score:.6f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Feature importance test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("🌱 IRRIGATION PREDICTION SYSTEM - INTEGRATION TEST SUITE")
    print("="*70)
    
    results = {
        "Model Loading": test_model_loading(),
    }
    
    pred_result = test_prediction()
    results["Prediction"] = pred_result is not False
    
    if pred_result and pred_result is not False:
        features_scaled, features_original = pred_result
        results["SHAP Explanation"] = test_shap_explanation(features_scaled, features_original)
        results["Feature Importance"] = test_feature_importance()
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:25s} {status}")
    
    print("="*70)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready for deployment.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Review errors above.")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
