"""
Interpretability Layer for Irrigation Prediction Model
Provides SHAP-based explanations for model predictions
"""

from .shap_explainer import ShapService

__all__ = ['ShapService']
