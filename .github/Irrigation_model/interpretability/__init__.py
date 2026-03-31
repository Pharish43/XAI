"""Interpretability Layer - Explainability services for XAI"""

try:
    from .shap_explainer import ShapService
except ImportError as e:
    print(f"[WARNING] SHAP import failed: {e}")
    ShapService = None

try:
    from .lime_explainer import LimeService
except ImportError as e:
    print(f"[WARNING] LIME import failed: {e}")
    LimeService = None

__all__ = ['ShapService', 'LimeService']
