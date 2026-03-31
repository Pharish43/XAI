"""
SHAP-based Explainability Service
Provides feature importance and impact explanations for predictions
"""

import shap
import numpy as np
from typing import List, Dict, Any, Tuple


class ShapService:
    """
    SHAP (SHapley Additive exPlanations) service for model interpretability
    Ideal for tabular data and feature-level explanations
    """

    def __init__(self, model, background_data: np.ndarray = None):
        """
        Initialize SHAP explainer

        Args:
            model: Trained ML model (sklearn compatible)
            background_data: Background data for SHAP (random sample or training data)
        """
        self.model = model
        self.explainer = shap.Explainer(model)
        self.background_data = background_data

    def explain(self, input_data: np.ndarray, feature_names: List[str]) -> List[Dict[str, Any]]:
        """
        Generate SHAP explanations for predictions

        Args:
            input_data: Input features (single sample or batch)
            feature_names: List of feature names

        Returns:
            List of explanations with feature impacts
        """
        try:
            shap_values = self.explainer(input_data)

            # Handle single sample vs batch
            if len(input_data.shape) == 1:
                input_data = input_data.reshape(1, -1)

            explanations = []
            for sample_idx in range(input_data.shape[0]):
                sample_explanation = []

                for feature_idx, feature_name in enumerate(feature_names):
                    impact = float(shap_values.values[sample_idx, feature_idx])

                    sample_explanation.append({
                        "feature": feature_name,
                        "impact": impact,
                        "effect": "positive" if impact > 0 else "negative",
                        "magnitude": abs(impact)
                    })

                # Sort by magnitude
                sample_explanation.sort(key=lambda x: x["magnitude"], reverse=True)
                explanations.append(sample_explanation)

            return explanations[0] if len(explanations) == 1 else explanations

        except Exception as e:
            return {"error": f"SHAP explanation failed: {str(e)}"}

    def explain_with_values(self, input_data: np.ndarray, feature_names: List[str]) -> Tuple[List[Dict], np.ndarray, float]:
        """
        Get SHAP values and base value for advanced visualization

        Args:
            input_data: Input features
            feature_names: Feature names

        Returns:
            Tuple of (explanations, shap_values, base_value)
        """
        try:
            shap_values = self.explainer(input_data)

            if len(input_data.shape) == 1:
                input_data = input_data.reshape(1, -1)

            explanations = []
            for sample_idx in range(input_data.shape[0]):
                sample_explanation = []

                for feature_idx, feature_name in enumerate(feature_names):
                    impact = float(shap_values.values[sample_idx, feature_idx])
                    feature_value = float(input_data[sample_idx, feature_idx])

                    sample_explanation.append({
                        "feature": feature_name,
                        "impact": impact,
                        "value": feature_value,
                        "effect": "positive" if impact > 0 else "negative"
                    })

                sample_explanation.sort(key=lambda x: abs(x["impact"]), reverse=True)
                explanations.append(sample_explanation)

            return (explanations[0] if len(explanations) == 1 else explanations,
                    shap_values.values,
                    float(shap_values.base_values[0]))

        except Exception as e:
            return {"error": str(e)}, None, None

    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """
        Get global feature importance from SHAP values

        Args:
            feature_names: Feature names

        Returns:
            Dictionary of feature importance scores
        """
        try:
            # This requires multiple samples to be meaningful
            if hasattr(self.explainer, 'expected_value'):
                importance = {}
                for idx, feature_name in enumerate(feature_names):
                    importance[feature_name] = 0  # Placeholder
                return importance
            return {}
        except Exception as e:
            return {"error": str(e)}
