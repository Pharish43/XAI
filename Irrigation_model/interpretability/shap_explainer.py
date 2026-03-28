"""
SHAP Explainer Service for Irrigation Prediction
Provides feature attribution and model interpretability
"""

import shap
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any


class ShapService:
    """
    SHAP (SHapley Additive exPlanations) service for interpreting model predictions.
    Explains feature contributions to the model's decisions.
    """

    def __init__(self, model, background_data: np.ndarray, feature_names: List[str]):
        """
        Initialize SHAP explainer.

        Args:
            model: Trained classifier model (e.g., GradientBoostingClassifier)
            background_data: Sample of training data for background (e.g., 100 samples)
            feature_names: List of feature names corresponding to model inputs
        """
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data
        
        # Create TreeExplainer for tree-based models
        try:
            self.explainer = shap.TreeExplainer(self.model)
        except Exception as e:
            print(f"[WARNING] Could not create TreeExplainer: {e}")
            self.explainer = None

    def explain_prediction(self, input_data: np.ndarray) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single prediction.

        Args:
            input_data: Single sample (1D or 2D array with 1 row)

        Returns:
            Dictionary with prediction and feature contributions
        """
        if self.explainer is None:
            return {"error": "Explainer not initialized"}

        # Ensure input is 2D
        if input_data.ndim == 1:
            input_data = input_data.reshape(1, -1)

        try:
            # Get prediction
            prediction = self.model.predict(input_data)[0]
            probabilities = self.model.predict_proba(input_data)[0]
            
            # Get SHAP values
            shap_values = self.explainer.shap_values(input_data)
            
            # Handle binary classification (SHAP returns array of 2 arrays)
            if isinstance(shap_values, list):
                # For binary, use class 1 (positive class)
                shap_vals = shap_values[prediction]
            else:
                shap_vals = shap_values[0]
            
            # Build feature contributions
            contributions = []
            for i, feature_name in enumerate(self.feature_names):
                contribution = {
                    "feature": feature_name,
                    "value": float(input_data[0, i]),
                    "impact": float(shap_vals[i]),
                    "effect": "positive" if shap_vals[i] > 0 else "negative" if shap_vals[i] < 0 else "neutral"
                }
                contributions.append(contribution)
            
            # Sort by absolute impact (most important first)
            contributions_sorted = sorted(
                contributions, 
                key=lambda x: abs(x["impact"]), 
                reverse=True
            )
            
            return {
                "prediction": int(prediction),
                "prediction_label": "Yes" if prediction == 1 else "No",
                "confidence": float(max(probabilities)),
                "probability_class_0": float(probabilities[0]),
                "probability_class_1": float(probabilities[1]),
                "feature_contributions": contributions_sorted,
                "base_value": float(self.explainer.expected_value) if hasattr(self.explainer, 'expected_value') else None
            }
        except Exception as e:
            return {"error": f"Explanation failed: {str(e)}"}

    def explain_batch(self, input_data: np.ndarray) -> List[Dict[str, Any]]:
        """
        Generate SHAP explanations for multiple predictions.

        Args:
            input_data: Multiple samples (2D array)

        Returns:
            List of explanation dictionaries
        """
        explanations = []
        for i in range(len(input_data)):
            explanation = self.explain_prediction(input_data[i:i+1])
            explanations.append(explanation)
        return explanations

    def get_feature_importance(self, input_data: np.ndarray) -> Dict[str, float]:
        """
        Get overall feature importance based on SHAP values.

        Args:
            input_data: Input data for calculating importance

        Returns:
            Dictionary with feature names and importance scores
        """
        if self.explainer is None:
            return {}

        try:
            shap_values = self.explainer.shap_values(input_data)
            
            # Handle binary classification
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class
            
            # Mean absolute SHAP value = feature importance
            importance = np.abs(shap_values).mean(axis=0)
            
            importance_dict = {
                self.feature_names[i]: float(importance[i])
                for i in range(len(self.feature_names))
            }
            
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        except Exception as e:
            print(f"[ERROR] Feature importance calculation failed: {e}")
            return {}
