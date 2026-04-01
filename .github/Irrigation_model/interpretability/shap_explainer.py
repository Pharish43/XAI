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

    def __init__(self, model_or_predict_fn, background_data: np.ndarray = None):
        """
        Initialize SHAP explainer

        Args:
            model_or_predict_fn: Trained ML model or predict function
            background_data: Background data for SHAP (random sample or training data)
        """
        self.model = model_or_predict_fn
        self.explainer = None
        self.background_data = background_data

        # Try different explainer initialization strategies
        try:
            # Try with KernelExplainer (model-agnostic, works with any function)
            if background_data is not None:
                self.explainer = shap.KernelExplainer(model_or_predict_fn, background_data)
            else:
                # Use KernelExplainer with random background
                self.explainer = shap.KernelExplainer(model_or_predict_fn, shap.sample(np.random.randn(10, 26), 10))
            print("[OK] Using SHAP KernelExplainer")
        except Exception as e1:
            try:
                # Fallback: Try TreeExplainer if available
                self.explainer = shap.TreeExplainer(model_or_predict_fn)
                print("[OK] Using SHAP TreeExplainer")
            except Exception as e2:
                print(f"[WARNING] SHAP initialization failed: {e1}, {e2}")

    def explain(self, input_data: np.ndarray, feature_names: List[str]) -> List[Dict[str, Any]]:
        """
        Generate SHAP explanations for predictions

        Args:
            input_data: Input features (single sample or batch)
            feature_names: List of feature names

        Returns:
            List of explanations with feature impacts
        """
        if self.explainer is None:
            return {"error": "SHAP explainer not initialized"}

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
        if self.explainer is None:
            return {"error": "SHAP explainer not initialized"}, None, None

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
