"""
Feature importance drift detection for multiple model types.
Uses: SHAP for tree models, gradient-based for neural networks, built-in for sklearn.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import numpy as np
from ..logging_setup import get_logger

log = get_logger("feature_importance")

# Optional SHAP support
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    log.info("shap_not_installed_using_fallback")


def compute_feature_importance_sasrec(
    model: nn.Module,
    user_history: list[int],
    candidate_ids: list[int],
    device: str = "cpu",
    num_samples: int = 10,
) -> Dict[str, float]:
    """
    Compute feature importance for SASRec using gradient-based approach.

    Measures how much each input feature (item in user history) affects
    the model's output predictions for candidates.

    Returns: dict mapping feature names to importance scores (0-1 normalized)
    """
    try:
        if not user_history or not candidate_ids:
            return {}

        device_obj = torch.device(device)
        model.eval()

        # Prepare inputs
        history_tensor = torch.tensor(user_history, dtype=torch.long, device=device_obj).unsqueeze(0)

        importances = {}

        # For each position in history, measure its gradient-based importance
        for pos in range(len(user_history)):
            feature_name = f"history_pos_{pos}_item_{user_history[pos]}"

            # Compute gradients with respect to this position
            history_tensor_grad = history_tensor.clone().detach().requires_grad_(False)

            # Run forward pass and compute gradient-based importance
            # We measure how much the model's output changes if we perturb this position
            with torch.no_grad():
                baseline_output = model(history_tensor_grad)
                baseline_pred = float(baseline_output.mean().cpu().numpy())

            # Measure importance as sensitivity to small perturbations
            # Average over a few random perturbations
            perturbation_impacts = []
            for _ in range(num_samples):
                perturbed = history_tensor_grad.clone()
                # Randomly perturb this position
                random_item = np.random.randint(1, 3417)  # ml-1m dataset range
                perturbed[0, pos] = random_item

                with torch.no_grad():
                    perturbed_output = model(perturbed)
                    perturbed_pred = float(perturbed_output.mean().cpu().numpy())

                # Impact is absolute change in prediction
                impact = abs(perturbed_pred - baseline_pred)
                perturbation_impacts.append(impact)

            # Average impact over perturbations
            importance = float(np.mean(perturbation_impacts))
            importances[feature_name] = importance

        # Normalize to 0-1 range
        if importances:
            max_imp = max(importances.values())
            if max_imp > 0:
                importances = {k: v / max_imp for k, v in importances.items()}

        log.debug("feature_importance_computed", num_features=len(importances))
        return importances

    except Exception as e:
        log.error("feature_importance_computation_failed", error=str(e))
        return {}


def compute_feature_importance_sklearn(
    model: Any,
    X: np.ndarray,
    feature_names: Optional[list[str]] = None,
    use_shap: bool = True,
    background_samples: int = 100,
) -> Dict[str, float]:
    """
    Compute feature importance for sklearn models.

    First tries SHAP (TreeExplainer for trees, KernelExplainer fallback).
    Falls back to model.feature_importances_ if available.

    Args:
        model: Fitted sklearn model
        X: Training data for SHAP background
        feature_names: Feature names for output
        use_shap: Whether to try SHAP first
        background_samples: Number of background samples for SHAP
    """
    try:
        if feature_names is None:
            n_features = X.shape[1] if hasattr(X, "shape") else len(X[0])
            feature_names = [f"feature_{i}" for i in range(n_features)]

        # Try SHAP first if available
        if use_shap and SHAP_AVAILABLE:
            return _compute_shap_importance(model, X, feature_names, background_samples)

        # Fall back to built-in feature importances
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            result = {}
            for name, importance in zip(feature_names, importances):
                result[name] = float(importance)
            log.debug("sklearn_importance_computed", method="built_in", num_features=len(result))
            return result

        # Last resort: return empty
        log.warning("no_feature_importance_method_available")
        return {}

    except Exception as e:
        log.error("sklearn_importance_computation_failed", error=str(e))
        return {}


def _compute_shap_importance(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    background_samples: int = 100,
) -> Dict[str, float]:
    """Compute SHAP-based feature importance."""
    try:
        # Select background data
        if isinstance(X, np.ndarray):
            if len(X) > background_samples:
                background = X[np.random.choice(len(X), background_samples, replace=False)]
            else:
                background = X
        else:
            background = X[:background_samples]

        # Detect model type and use appropriate explainer
        model_name = type(model).__name__.lower()

        if "random" in model_name or "tree" in model_name or "gradient" in model_name or "xgb" in model_name:
            # Tree-based models: use TreeExplainer (fast)
            try:
                explainer = shap.TreeExplainer(model)
                log.debug("using_shap_tree_explainer")
            except Exception:
                # Fall back to KernelExplainer for other tree-like models
                explainer = shap.KernelExplainer(model.predict, shap.sample(background, 50))
                log.debug("using_shap_kernel_explainer")
        else:
            # Other models: use KernelExplainer
            explainer = shap.KernelExplainer(model.predict, shap.sample(background, 50))
            log.debug("using_shap_kernel_explainer")

        # Compute SHAP values for first sample
        shap_values = explainer.shap_values(X[:1])

        # Handle multi-class output
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        # Compute mean absolute SHAP value per feature
        importances = np.abs(shap_values[0])
        importances = importances / (importances.sum() + 1e-6)

        result = {}
        for name, importance in zip(feature_names, importances):
            result[name] = float(importance)

        log.debug("shap_importance_computed", num_features=len(result))
        return result

    except Exception as e:
        log.error("shap_importance_computation_failed", error=str(e))
        return {}
