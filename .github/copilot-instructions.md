# Copilot workspace instructions for Irrigation_model

This repository contains an **end-to-end Explainable AI (XAI) system** for irrigation prediction combining ML models, SHAP explanations, REST API, and an interactive web UI.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────┐
│  Client Layer (Streamlit UI)            │
│  app_streamlit.py                       │
└────────────────┬────────────────────────┘
                 │ HTTP/JSON
┌────────────────▼────────────────────────┐
│  API Layer (Flask REST API)             │
│  api/app.py                             │
└────────────────┬────────────────────────┘
                 │ Python Objects
┌────────────────▼────────────────────────┐
│  Interpretability (SHAP Explainer)      │
│  interpretability/shap_explainer.py     │
└────────────────┬────────────────────────┘
                 │ NumPy/Scikit-learn
┌────────────────▼────────────────────────┐
│  ML Model (Gradient Boosting, 99.75%)   │
│  production_model.py                    │
└─────────────────────────────────────────┘
```

## 📁 Project Structure

```
Irrigation_model/
├── production_model.py              # Model loader & predictor (core)
├── irrigation_predict.py            # Original demo script
├── app_streamlit.py                 # Interactive web client ⭐
├── requirements.txt                 # All dependencies
├── README.md                        # Full documentation
│
├── api/
│   └── app.py                      # Flask REST API server
│
├── interpretability/               # SHAP-based explanations
│   ├── __init__.py
│   └── shap_explainer.py
│
├── test_integration.py              # Full system integration tests
├── Dockerfile                       # Docker container definition
├── docker-compose.yml               # Multi-container orchestration
├── .gitignore                       # Git exclusions
│
├── cropdata_updated.csv             # Training data
├── irrigation_prediction.csv        # Prediction outputs
│
└── Model artifacts (pickle files):
    ├── irrigation_model_best.pkl
    ├── irrigation_scaler.pkl
    └── irrigation_label_encoders.pkl
```

## 🚀 Quick Start

```bash
cd Irrigation_model

# Option 1: Local development
pip install -r requirements.txt
python api/app.py              # Terminal 1: Start API on port 5000
streamlit run app_streamlit.py # Terminal 2: Start UI on port 8501

# Option 2: Docker containers
docker-compose up              # Start both services automatically
```

Then open: **http://localhost:8501**

## 🔌 API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/health` | Health check |
| POST | `/predict` | Prediction only |
| POST | `/explain` | Explanation only (requires previous prediction) |
| POST | `/predict-with-explain` | ⭐ Prediction + explanation combined |
| GET | `/feature-importance` | Overall feature importance |

All endpoints accept 26 features as JSON array.

## 💡 Key Modules

### `production_model.py` (Core)
- `load_production_model()` — Loads model, scaler, encoders
- `predict(features_array)` — Single prediction
- Simple, reusable, consistent interface

### `api/app.py` (REST API Server)
- Flask app with CORS enabled
- 5 endpoints for prediction + explanation
- Automatically loads and serves model + SHAP explainer
- Error handling and validation

### `interpretability/shap_explainer.py` (Explainability)
- `ShapService` class wraps SHAP TreeExplainer
- Methods: `explain_prediction()`, `explain_batch()`, `get_feature_importance()`
- Returns structured feature contributions + impact scores

### `app_streamlit.py` (Web UI)
- Interactive Streamlit app for farmers + decision-makers
- 3 input modes: Manual, Random, CSV Upload
- Displays: Prediction, Confidence, Feature Contributions, Visualizations
- Real-time updates with feature changes

## 🧪 Testing

```bash
# Run integration test suite
python test_integration.py

# Tests:
# ✅ Model loading
# ✅ Basic prediction
# ✅ SHAP explanations
# ✅ Feature importance calculation
```

## 📋 Feature List (26 Total)

| Category | Features | Count |
|----------|----------|-------|
| Soil (7) | moisture, nitrogen, phosphorus, potassium, pH, temperature, conductivity | 7 |
| Climate (4) | rainfall, humidity, temperature, wind_speed | 4 |
| Crop/Region (3) | crop_type, region, season | 3 |
| Remote Sensing (2) | ndvi, evapotranspiration | 2 |
| Water (4) | groundwater_depth, drainage_quality, irrigation_frequency, water_source | 4 |
| Fertilizer/Pests (4) | fertilizer_type, fertilizer_dose, pest_incidence, disease_incidence | 4 |
| Farm Info (2) | farmer_experience, field_size, elevation | 2 |

## 📝 What to Edit

### Adding New Features
1. Update feature list in `production_model.py`
2. Add defaults in `app_streamlit.py` → `get_feature_defaults()`
3. Retrain model with new feature count

### Extending the API
- Edit `api/app.py` → add new endpoints
- Maintain request/response JSON schema consistency

### Customizing UI
- Edit `app_streamlit.py` → modify Streamlit components
- CSS and visualizations are configurable

### Model Updates
- Replace pickle files (`.pkl`) with new trained models
- Keep filenames consistent: `irrigation_model_best.pkl`, `irrigation_scaler.pkl`, `irrigation_label_encoders.pkl`
- Tests will validate new model automatically

## 🎯 Design Principles

✅ **Modular**: Each layer is independent (can swap UI, API, or explainer)
✅ **Reusable**: Core `production_model.py` can be imported standalone
✅ **Reproducible**: All dependencies in `requirements.txt`, tests in `test_integration.py`
✅ **Deployable**: Docker support for local/cloud deployment
✅ **Extensible**: Easy to add LIME, new models, or data sources

## 🚨 Notes for Copilot

- **Core file**: `production_model.py` is the foundation; preserve its interface
- **Explainability**: SHAP initialization is expensive; cached on first use
- **Performance**: Streamlit caches feature lookups with `@st.cache_data`
- **API format**: All endpoint responses use JSON; validate 26 features consistently
- **Testing**: Run `test_integration.py` before deployment
- **Deployment**: Use `docker-compose up` for full system; `python api/app.py` for API-only
- **Troubleshooting**: If SHAP fails, check environment has scikit-learn + numpy installed
