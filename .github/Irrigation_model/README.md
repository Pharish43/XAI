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
- 6 simplified input features for irrigation water prediction
- Handles sensor data and environmental conditions

### 2. **Interpretability Layer** - `interpretability/`
- **SHAP Explainer** (`shap_explainer.py`): Feature-level explanations using Shapley values
- **LIME Explainer** (`lime_explainer.py`): Local model-agnostic explanations (optional)
- Provides "why" behind every prediction

### 3. **API Layer** - `api/index.php` (PHP)
- PHP REST API with multiple endpoints
- Calls Python helper (`prediction_helper.py`) for ML inference
- `/health` - Health check
- `/model-info` - Model metadata
- `/predict-with-explain` - **RECOMMENDED** (Combined)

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

### Step 3: Start PHP API Server

**Option A: Built-in PHP Server (Development)**
```bash
cd c:\Users\djharish\XAI\XAI\.github\Irrigation_model
php -S localhost:8000 -t .
```

**Option B: Apache/Nginx (Production)**
See [API_PHP_CONFIG.md](API_PHP_CONFIG.md) for setup instructions.

### Step 4: Start Streamlit Client (in another terminal)
```bash
streamlit run app_streamlit.py
```

Opens UI at `http://localhost:8501`

**API will be available at:**
- Health: `http://localhost:8000/api/health`
- Model Info: `http://localhost:8000/api/model-info`
- Predictions: `POST http://localhost:8000/api/predict-with-explain`

## 📊 API Usage

### Example: Predict + Explain (Recommended)
```bash
curl -X POST http://localhost:8000/api/predict-with-explain \
  -H "Content-Type: application/json" \
  -d '{
    "features": [7.0, 70, 25, 65, 100, 8]
  }'
```

**Feature Order:** [Soil_pH, Soil_Moisture, Temperature, Humidity, Rainfall_mm, Sunlight_Hours]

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

## 🔍 Feature Definitions (6 Features)

| # | Feature | Range | Description |
|---|---------|-------|-------------|
| 1 | Soil_pH | 4.5-8.5 | Soil acidity/alkalinity |
| 2 | Soil_Moisture | 10-100% | Soil water saturation |
| 3 | Temperature | 10-40°C | Ambient temperature |
| 4 | Humidity | 20-100% | Relative humidity |
| 5 | Rainfall_mm | 0-500mm | Recent rainfall |
| 6 | Sunlight_Hours | 0-24h | Daily sunlight hours |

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
├── prediction_helper.py          # Python helper for PHP API
├── requirements.txt              # Python dependencies
├── api/
│   ├── index.php                # PHP API server
│   └── .htaccess                # Apache routing
├── interpretability/
│   ├── __init__.py
│   ├── shap_explainer.py        # SHAP explanation service
│   └── lime_explainer.py        # LIME explanation service (optional)
├── app_streamlit.py             # Interactive UI
├── test_integration.py           # Integration tests
├── README.md                     # Full documentation
├── QUICKSTART.md                # Quick start guide
├── API_PHP_CONFIG.md            # PHP API configuration
└── CLAUDE.md                    # Claude Code configuration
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
