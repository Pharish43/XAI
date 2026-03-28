# 🌱 Explainable Irrigation Prediction System

A production-ready **end-to-end Explainable AI (XAI) system** for irrigation prediction combining:
- **99.75% Accuracy** Gradient Boosting Classifier
- **SHAP-based explanations** for model interpretability
- **REST API** for integration
- **Interactive Streamlit UI** for farmers and decision-makers

## 🎯 System Architecture

```
┌─────────────────────────────────────────────────┐
│         User Interaction Layer                   │
│  (Streamlit Web App / Mobile App)               │
└────────────────────┬────────────────────────────┘
                     │ HTTP/JSON
┌────────────────────▼────────────────────────────┐
│         API Layer (Flask)                       │
│  /predict | /explain | /predict-with-explain   │
└────────────────────┬────────────────────────────┘
                     │ Python Objects
┌────────────────────▼────────────────────────────┐
│   Interpretability Layer (SHAP)                 │
│  Provides Feature Attribution & Explanations    │
└────────────────────┬────────────────────────────┘
                     │ NumPy/Scikit-learn
┌────────────────────▼────────────────────────────┐
│   Intelligence Layer (ML Model)                 │
│  Gradient Boosting Classifier (99.75% acc)     │
└─────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
Irrigation_model/
├── production_model.py              # Model loader & predictor
├── irrigation_predict.py           # Original demo script
├── cropdata_updated.csv            # Training data
├── irrigation_prediction.csv       # Prediction outputs
│
├── interpretability/               # Explainability Layer
│   ├── __init__.py
│   └── shap_explainer.py          # SHAP service for explanations
│
├── api/                           # REST API Layer
│   └── app.py                     # Flask API server
│
├── app_streamlit.py               # Client Application (Streamlit)
├── requirements.txt               # Dependencies
├── README.md                      # This file
│
└── irrigation_model_best.pkl      # Trained model artifact
    irrigation_scaler.pkl          # Feature scaler
    irrigation_label_encoders.pkl  # Categorical encoders
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Navigate to project directory
cd Irrigation_model

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### 2. Start the API Server

```bash
# In one terminal
python api/app.py

# Expected output:
# ======================================================================
# IRRIGATION PREDICTION API
# ======================================================================
# Available Endpoints:
#   GET  /health               - Health check
#   POST /predict              - Prediction only
#   POST /explain              - Explanation only
#   POST /predict-with-explain - Prediction + Explanation ✨
#   GET  /feature-importance   - Feature importance scores
# Starting server on http://0.0.0.0:5000
```

### 3. Start the Streamlit Client (New Terminal)

```bash
streamlit run app_streamlit.py

# Expected output:
# 
#   You can now view your Streamlit app in your browser.
#   
#   Local URL: http://localhost:8501
```

### 4. Access the UI

Open your browser and navigate to: **http://localhost:8501**

## 📊 Features

### 🔮 Prediction
- **Input 26 agricultural features**
- Get **prediction + confidence score**
- View probability distribution

### 💡 Explanation
- **SHAP-based feature attribution**
- Understand **which features influenced the decision**
- See **positive vs. negative impacts**
- Ranked by importance

### 🔄 Interactive Features
- **Manual input**: Enter sensor values directly
- **Random sampling**: Generate sample data
- **CSV upload**: Load batch predictions
- **Real-time updates**: Change features and see explanation updates

### 📈 Visualizations
- Confidence gauge charts
- Feature contribution bar charts
- Probability distributions
- Interactive exploration tables

## 🔌 API Endpoints

### GET `/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "explainer_ready": true
}
```

---

### POST `/predict`
Get prediction without explanation.

**Request:**
```json
{
  "features": [35.0, 200.0, 50.0, 250.0, 6.5, 25.0, 500.0, 100.0, 60.0, 25.0, 10.0, 2, 5, 1, 0.6, 4.0, 10.0, 7, 7.0, 1, 2, 200.0, 2.0, 1.0, 15.0, 5.0, 500.0]
}
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "Irrigation Needed",
  "confidence": 0.9875,
  "probability_no_irrigation": 0.0125,
  "probability_irrigation_needed": 0.9875
}
```

---

### POST `/explain`
Get explanation with SHAP values.

**Request:**
```json
{
  "features": [35.0, 200.0, 50.0, 250.0, 6.5, 25.0, 500.0, 100.0, 60.0, 25.0, 10.0, 2, 5, 1, 0.6, 4.0, 10.0, 7, 7.0, 1, 2, 200.0, 2.0, 1.0, 15.0, 5.0, 500.0]
}
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "Yes",
  "confidence": 0.9875,
  "feature_contributions": [
    {
      "feature": "soil_moisture",
      "value": 35.0,
      "impact": 0.1234,
      "effect": "positive"
    },
    ...
  ],
  "base_value": 0.5
}
```

---

### POST `/predict-with-explain` ⭐ (RECOMMENDED)
Get both prediction AND explanation in one call.

**Request:**
```json
{
  "features": [35.0, 200.0, 50.0, 250.0, 6.5, 25.0, 500.0, 100.0, 60.0, 25.0, 10.0, 2, 5, 1, 0.6, 4.0, 10.0, 7, 7.0, 1, 2, 200.0, 2.0, 1.0, 15.0, 5.0, 500.0]
}
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_label": "Irrigation Needed",
  "confidence": 0.9875,
  "probability_no_irrigation": 0.0125,
  "probability_irrigation_needed": 0.9875,
  "explanation": {
    "prediction": 1,
    "feature_contributions": [...],
    "base_value": 0.5
  },
  "feature_names": [...]
}
```

---

### GET `/feature-importance`
Get overall feature importance across the dataset.

**Response:**
```json
{
  "feature_importance": {
    "rainfall": 0.3456,
    "soil_moisture": 0.2891,
    "temperature": 0.2123,
    ...
  }
}
```

## 📋 Feature List (26 Features)

### Soil Properties (7 features)
- `soil_moisture` - Soil water content (%)
- `soil_nitrogen` - Nitrogen levels (mg/kg)
- `soil_phosphorus` - Phosphorus levels (mg/kg)
- `soil_potassium` - Potassium levels (mg/kg)
- `soil_ph` - Soil pH level
- `soil_temperature` - Soil temperature (°C)
- `soil_conductivity` - Electrical conductivity (ms/m)

### Climate/Weather (4 features)
- `rainfall` - Recent rainfall (mm)
- `humidity` - Air humidity (%)
- `temperature` - Air temperature (°C)
- `wind_speed` - Wind speed (km/h)

### Crop & Region (3 features)
- `crop_type` - Type of crop (categorical)
- `region` - Geographic region (categorical)
- `season` - Current season (categorical)

### Remote Sensing (2 features)
- `ndvi` - Normalized Difference Vegetation Index
- `evapotranspiration` - Water demand (mm/day)

### Water Management (4 features)
- `groundwater_depth` - Groundwater table depth (m)
- `drainage_quality` - Drainage efficiency (0-10)
- `irrigation_frequency` - Days between irrigations
- `water_source` - Type of water source (categorical)

### Fertilizer & Pests (4 features)
- `fertilizer_type` - Fertilizer type (categorical)
- `fertilizer_dose` - Applied dose (kg/ha)
- `pest_incidence` - Pest presence level (0-10)
- `disease_incidence` - Disease level (0-10)

### Farm Information (2 features)
- `farmer_experience` - Years of experience
- `field_size` - Field area (hectares)
- `elevation` - Field elevation (m)

## 🧪 Testing

### Manual API Test

```bash
# Health check
curl http://localhost:5000/health

# Prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [35, 200, 50, 250, 6.5, 25, 500, 100, 60, 25, 10, 2, 5, 1, 0.6, 4, 10, 7, 7, 1, 2, 200, 2, 1, 15, 5, 500]
  }'
```

### Python Client Example

```python
import requests
import json

# API endpoint
API_URL = "http://localhost:5000"

# Sample features
features = [35, 200, 50, 250, 6.5, 25, 500, 100, 60, 25, 10, 2, 5, 1, 0.6, 4, 10, 7, 7, 1, 2, 200, 2, 1, 15, 5, 500]

# Get prediction with explanation
response = requests.post(
    f"{API_URL}/predict-with-explain",
    json={"features": features}
)

result = response.json()

# Print results
print(f"Prediction: {result['prediction_label']}")
print(f"Confidence: {result['confidence']*100:.2f}%")
print("\nTop factors:")
for contrib in result['explanation']['feature_contributions'][:5]:
    print(f"  {contrib['feature']}: {contrib['impact']:.4f} ({contrib['effect']})")
```

## 📦 Model Details

- **Algorithm**: Gradient Boosting Classifier (GradientBoostingClassifier)
- **Accuracy**: 99.75%
- **Training Samples**: ~10,000
- **Test Set Performance**: 99.75% accuracy
- **Feature Count**: 26
- **Output Classes**: 
  - 0: No irrigation needed
  - 1: Irrigation needed

## 🔧 Customization

### Change API Port
Edit `api/app.py`:
```python
api.run(host='0.0.0.0', port=8000, debug=True)  # Change port from 5000 to 8000
```

### Configure Streamlit Settings
Create `.streamlit/config.toml`:
```toml
[server]
port = 8502

[theme]
primaryColor = "#2ecc71"
```

### Add More Features
1. Update `production_model.py` with new feature names
2. Add feature defaults in `app_streamlit.py` (`get_feature_defaults()`)
3. Retrain the model with new features

## 🐛 Troubleshooting

### Streamlit Can't Connect to API
- Ensure Flask server is running: `python api/app.py`
- Check API URL in `.streamlit/secrets.toml`
- Verify firewall allows local connections

### Model Not Loading
```
[ERROR] Failed to load production model: [Errno 2] No such file or directory
```
- Ensure pickle files exist in `Irrigation_model/` directory
- Run from correct working directory

### SHAP Issues
- SHAP may take time on first explanation (creates explainer)
- For large datasets, use background sampling
- See `shap_explainer.py` for optimization options

## 📚 References

- [SHAP Documentation](https://shap.readthedocs.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn ML Models](https://scikit-learn.org/)

## 💡 Future Enhancements

- [ ] Database integration for prediction history
- [ ] Batch prediction mode
- [ ] Model retraining pipeline
- [ ] Federated learning support
- [ ] Mobile app wrapper
- [ ] Edge deployment (TinyML)
- [ ] A/B testing framework
- [ ] Custom alert thresholds

## 📝 License

This project is provided as-is for irrigation prediction and decision support.

## 👥 Contributing

Contributions welcome! Areas for enhancement:
- Performance optimizations
- Additional explanation methods (LIME, etc.)
- Mobile UI improvements
- Cloud deployment guides

---

**Built with ❤️ for sustainable agriculture**

🌾 Questions? Check the documentation or open an issue. 🌾
