"""
Feature importance drift detection for recommendation models.
Uses gradient-based approach (sensitive to input changes) for SASRec.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import numpy as np
from ..logging_setup import get_logger

log = get_logger("feature_importance")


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
) -> Dict[str, float]:
    """
    Compute feature importance for sklearn models (tree-based, etc).
    Uses model.feature_importances_ if available.
    """
    try:
        if not hasattr(model, "feature_importances_"):
            log.warning("model_does_not_have_feature_importances")
            return {}

        importances = model.feature_importances_

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]

        result = {}
        for name, importance in zip(feature_names, importances):
            result[name] = float(importance)

        log.debug("feature_importance_computed", num_features=len(result))
        return result

    except Exception as e:
        log.error("sklearn_importance_computation_failed", error=str(e))
        return {}
