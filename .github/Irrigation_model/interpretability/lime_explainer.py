"""
LIME-based Explainability Service (Optional)
Local Interpretable Model-agnostic Explanations
"""

try:
    from lime import lime_tabular
except ImportError:
    try:
        import lime.tabular as lime_tabular
    except ImportError:
        lime_tabular = None

import numpy as np
from typing import List, Dict, Any


class LimeService:
    """
    LIME service for local, model-agnostic explanations
    Useful as complement to SHAP for understanding local decisions
    """

    def __init__(self, model, training_data: np.ndarray, feature_names: List[str]):
        """
        Initialize LIME explainer

        Args:
            model: Trained ML model
            training_data: Training data for fitting the explainer
            feature_names: Names of features
        """
        self.model = model
        self.feature_names = feature_names

        if lime_tabular is None:
            raise ImportError("LIME package is not properly installed")

        self.explainer = lime_tabular.LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            class_names=['No', 'Yes'],
            mode='classification'
        )

    def explain(self, input_data: np.ndarray, num_features: int = 10) -> List[Dict[str, Any]]:
        """
        Generate LIME explanations

        Args:
            input_data: Input features (single sample)
            num_features: Number of features to explain

        Returns:
            List of explanation tuples (feature, importance)
        """
        try:
            if len(input_data.shape) > 1:
                input_data = input_data[0]

            # Make prediction for explanation
            prediction = self.model.predict([input_data])[0]

            # Generate LIME explanation
            exp = self.explainer.explain_instance(
                input_data,
                self.model.predict_proba,
                num_features=num_features
            )

            # Convert to structured format
            explanations = []
            for feature_name, importance in exp.as_list():
                explanations.append({
                    "feature": feature_name,
                    "importance": importance,
                    "effect": "positive" if importance > 0 else "negative"
                })

            return explanations

        except Exception as e:
            return {"error": f"LIME explanation failed: {str(e)}"}
