# 🌱 Irrigation XAI System - End-to-End Explainable AI

A complete Explainable AI (XAI) system for irrigation prediction using SHAP explanations.

## 🎯 System Overview

```
User Input (Sensors/Manual)
         ↓
    Flask API (/predict-with-explain)
         ↓
ML Model (99.75% accuracy)
         ↓
SHAP Explainer (Feature Importance)
         ↓
Streamlit UI (Interactive Visualization)
         ↓
Farmer/App (Actionable Insights)
```

## 📦 Architecture

### 1. **Intelligence Layer** - `production_model.py`
- Pre-trained Gradient Boosting Classifier (99.75% accuracy)
- 26 input features for comprehensive irrigation prediction
- Handles sensor data and categorical encodings

### 2. **Interpretability Layer** - `interpretability/`
- **SHAP Explainer** (`shap_explainer.py`): Feature-level explanations using Shapley values
- **LIME Explainer** (`lime_explainer.py`): Local model-agnostic explanations (optional)
- Provides "why" behind every prediction

### 3. **API Layer** - `api/app.py`
- Flask REST API with multiple endpoints
- `/predict` - Prediction only
- `/explain` - Explanation only
- `/predict-with-explain` - **RECOMMENDED** (Combined)
- `/model-info` - Model metadata
- `/health` - Health check

### 4. **Client Application** - `app_streamlit.py`
- Interactive Streamlit UI
- Real-time predictions with confidence scores
- SHAP-based feature importance visualization
- What-if analysis (modify inputs to see prediction changes)
- Sample datasets for quick testing

## 🚀 Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Model Files
Make sure these files are in the project directory:
- `irrigation_model_best.pkl` (trained model)
- `irrigation_scaler.pkl` (feature scaler)
- `irrigation_label_encoders.pkl` (categorical encoders)

### Step 3: Start Flask API
```bash
python api/app.py
```
Expected output:
```
==================================================
🌱 Irrigation XAI System - Flask API
==================================================
✅ Models initialized successfully
📡 Starting API server...
   Health: http://localhost:5000/health
   Info:   http://localhost:5000/model-info
   POST /predict-with-explain
==================================================
```

### Step 4: Start Streamlit Client (in another terminal)
```bash
streamlit run app_streamlit.py
```
Opens UI at `http://localhost:8501`

## 📊 API Usage

### Example: Predict + Explain (Recommended)
```bash
curl -X POST http://localhost:5000/predict-with-explain \
  -H "Content-Type: application/json" \
  -d '{
    "features": [25, 65, 70, 100, 150, 120, 80, 7.0, 1.5, 8, 150, 2, 15, 100, 3, 200, 8, 9, 2, 5, 2, 3, 2, 3, 75, 3]
  }'
```

### Response:
```json
{
  "prediction": {
    "class": 1,
    "label": "Irrigation Needed",
    "confidence": 99.5
  },
  "probabilities": {
    "no_irrigation": 0.005,
    "irrigation_needed": 0.995
  },
  "explanation": {
    "method": "SHAP",
    "features": [
      {
        "feature": "Soil_Moisture",
        "impact": -0.2145,
        "value": 70,
        "effect": "negative"
      },
      ...
    ],
    "top_positive": [...],
    "top_negative": [...]
  }
}
```

## 🔍 Feature Definitions (26 Features)

| # | Feature | Range | Description |
|---|---------|-------|-------------|
| 1 | Temperature | 10-40°C | Ambient temperature |
| 2 | Humidity | 20-100% | Relative humidity |
| 3 | Soil_Moisture | 10-100% | Soil water saturation |
| 4 | Rainfall | 0-500mm | Recent rainfall |
| 5 | Nitrogen | 0-300mg/kg | Soil nitrogen |
| 6 | Potassium | 0-250mg/kg | Soil potassium |
| 7 | Phosphorus | 0-200mg/kg | Soil phosphorus |
| 8 | pH | 4.5-8.5 | Soil pH level |
| 9-26 | Various | See ranges | Additional soil, climate, crop data |

## 📈 Understanding SHAP Explanations

### What is SHAP?
SHAP (SHapley Additive exPlanations) uses Shapley values from cooperative game theory to explain predictions:
- **Positive Impact**: Feature pushes prediction towards "Irrigation Needed"
- **Negative Impact**: Feature pushes prediction towards "No Irrigation"
- **Magnitude**: Strength of the impact

### Example Interpretation:
```
✅ Positive Factors:
  - Soil_Moisture: +0.2145 (High soil dryness suggests irrigation needed)
  - Rainfall: +0.1234 (Insufficient rainfall)

❌ Negative Factors:
  - pH: -0.0456 (Optimal pH reduces irrigation need)
  - Humidity: -0.0234 (High humidity reduces need)
```

## 🎮 Using the Streamlit UI

### Input Modes:
1. **Manual Input**: Adjust each sensor value individually
2. **Sample Data**: Pre-configured scenarios (Optimal, Dry Season, Heavy Rain)
3. **Random Values**: Generate random feature combinations

### Interactive Analysis:
- Modify any feature using sliders
- See prediction update in real-time
- Understand which changes affect irrigation decision
- Build intuition about model behavior

## 🧪 Integration Testing

```bash
python test_integration.py
```

Tests:
- API connectivity
- Prediction accuracy
- Explanation generation
- End-to-end workflow

## 📁 Project Structure
```
Irrigation_model/
├── production_model.py           # Trained ML model loader
├── requirements.txt              # Python dependencies
├── api/
│   └── app.py                   # Flask API server
├── interpretability/
│   ├── __init__.py
│   ├── shap_explainer.py        # SHAP explanation service
│   └── lime_explainer.py        # LIME explanation service (optional)
├── app_streamlit.py             # Interactive UI
├── test_integration.py           # Integration tests
└── README.md                     # This file
```

## 🔐 Model Files Required

Create/ensure you have:
- `irrigation_model_best.pkl` - Trained model
- `irrigation_scaler.pkl` - Feature scaler
- `irrigation_label_encoders.pkl` - Category encoders

## 🐛 Troubleshooting

### API Won't Start
```
[ERROR] Model initialization failed: No such file
```
→ Ensure pickle files are in the working directory

### Streamlit Can't Connect to API
```
❌ Cannot connect to API
```
→ Make sure Flask is running on `http://localhost:5000`

### SHAP Explanation is Slow
→ SHAP values are computed per-prediction. This is normal for first request.

## 🚀 Production Deployment

### Using Docker
Create `Dockerfile`:
```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000 8501
CMD ["python", "api/app.py"]
```

### Using Docker Compose
```yaml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "5000:5000"
  ui:
    build: .
    ports:
      - "8501:8501"
    command: streamlit run app_streamlit.py
```

## 📚 Key Features

✅ **99.75% Accurate Predictions**
✅ **SHAP-based Explanations** (Industry Standard)
✅ **Interactive What-If Analysis**
✅ **Production-Ready API**
✅ **User-Friendly Streamlit UI**
✅ **Real-Time Explanations**
✅ **Confidence Scores**
✅ **Feature Importance Ranking**

## 🎓 References

- SHAP: https://github.com/slundberg/shap
- LIME: https://github.com/marcotcr/lime
- Flask: https://flask.palletsprojects.com/
- Streamlit: https://streamlit.io/

---

**Built with ❤️ for Explainable AI in Agriculture**
