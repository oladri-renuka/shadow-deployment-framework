"""
Scikit-learn model wrapper for shadow deployment.
Demonstrates integration with real ML models.
"""

import numpy as np
import time
from typing import Any, Dict
from .base import ModelServer, PredictionResult


class SklearnModelServer(ModelServer):
    """Wraps a scikit-learn model for serving."""

    def __init__(self, version: str, model, feature_count: int):
        """
        Args:
            version: Model version string
            model: Fitted sklearn model (e.g., RandomForestRegressor, LogisticRegression)
            feature_count: Number of input features
        """
        super().__init__(version, model_type=type(model).__name__)
        self.model = model
        self.feature_count = feature_count

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Run inference on features."""
        start_time = time.time()

        try:
            # Extract feature vector
            feature_vector = np.array(
                [features.get(f"feature_{i}", 0.0) for i in range(self.feature_count)]
            ).reshape(1, -1)

            # Forward pass
            if hasattr(self.model, "predict_proba"):
                # Classification: return probability of positive class
                predictions = self.model.predict_proba(feature_vector)
                prediction = float(predictions[0, 1] if predictions.shape[1] > 1 else predictions[0, 0])
            else:
                # Regression: return raw prediction
                prediction = float(self.model.predict(feature_vector)[0])

            latency_ms = (time.time() - start_time) * 1000

            self._record_prediction(latency_ms)

            return PredictionResult(
                value=prediction,
                latency_ms=latency_ms,
                metadata={"model_type": self.model_type, "feature_count": len(feature_vector[0])},
                is_null=False,
            )
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            self._record_prediction(latency_ms)
            return PredictionResult(
                value=None,
                latency_ms=latency_ms,
                metadata={"error": str(e)},
                is_null=True,
            )

    def _get_feature_count(self) -> int:
        return self.feature_count


def create_degraded_sklearn_model(base_model, degradation_type: str = "noise"):
    """
    Create a degraded version of a sklearn model by wrapping it.

    Degradation types:
    - 'noise': Add Gaussian noise to predictions
    - 'worse_model': Use a simpler/worse model
    """

    class DegradedSklearnWrapper(SklearnModelServer):
        def __init__(self, version: str, base_model_arg, feature_count: int, deg_type: str):
            super().__init__(version, base_model_arg, feature_count)
            self.degradation_type = deg_type

        def predict(self, features: Dict[str, Any]) -> PredictionResult:
            # Run parent prediction
            result = super().predict(features)

            if result.value is not None and self.degradation_type == "noise":
                # Add significant noise to degrade
                noise = np.random.normal(0, 0.2)
                result.value = float(result.value + noise)

            return result

    return DegradedSklearnWrapper("degraded", base_model, base_model.n_features_in_, degradation_type)
