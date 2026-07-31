"""
Scikit-learn model adapters for shadow deployment.
Supports: RandomForest, GradientBoosting, LogisticRegression, SVM, etc.
"""

from typing import Dict, Any
import numpy as np
from .base import ModelServer, PredictionResult
from ..logging_setup import get_logger

log = get_logger("sklearn_models")


class SklearnModelServer(ModelServer):
    """Adapter for scikit-learn models."""

    def __init__(
        self,
        version: str,
        model: Any,
        model_type: str = "sklearn",
        feature_names: list[str] = None,
    ):
        """
        Args:
            version: Model version identifier
            model: Fitted sklearn model (must have .predict() or .predict_proba())
            model_type: Type of model (RandomForest, GradientBoosting, etc.)
            feature_names: Optional list of feature names for SHAP
        """
        super().__init__(version, model_type=model_type)
        self.model = model
        self.feature_names = feature_names or [f"feature_{i}" for i in range(100)]

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """
        Score predictions with sklearn model.

        features should contain:
        - X: numpy array of shape (1, n_features) or list-like
        """
        import time
        start_time = time.time()

        try:
            X = features.get("X")
            if X is None:
                raise ValueError("features must contain 'X' (feature array)")

            # Ensure X is 2D
            if isinstance(X, (list, tuple)):
                X = np.array(X).reshape(1, -1)
            elif hasattr(X, "reshape"):
                if len(X.shape) == 1:
                    X = X.reshape(1, -1)

            # Make prediction
            if hasattr(self.model, "predict_proba"):
                # For classifiers: return probability of positive class
                probs = self.model.predict_proba(X)
                prediction = float(probs[0, 1]) if probs.shape[1] > 1 else float(probs[0, 0])
            else:
                # For regressors: return prediction value
                pred = self.model.predict(X)
                prediction = float(pred[0]) if hasattr(pred, "__len__") else float(pred)

            latency_ms = (time.time() - start_time) * 1000
            self._record_prediction(latency_ms)

            return PredictionResult(
                value=prediction,
                latency_ms=latency_ms,
                metadata={
                    "model_type": self.model_type,
                    "version": self.version,
                },
                is_null=False,
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            self._record_prediction(latency_ms)
            log.error("prediction_failed", error=str(e))
            return PredictionResult(
                value=None,
                latency_ms=latency_ms,
                metadata={"error": str(e)},
                is_null=True,
            )

    def _get_feature_count(self) -> int:
        """Get number of features."""
        if hasattr(self.model, "n_features_in_"):
            return self.model.n_features_in_
        return len(self.feature_names)


class DegradedSklearnModelServer(SklearnModelServer):
    """Scikit-learn model with controlled degradation."""

    def __init__(
        self,
        version: str,
        model: Any,
        model_type: str = "sklearn",
        degradation_type: str = "noise",  # noise, drop, latency, combined
        degradation_amount: float = 0.2,
        feature_names: list[str] = None,
    ):
        super().__init__(version, model, model_type, feature_names)
        self.degradation_type = degradation_type
        self.degradation_amount = degradation_amount

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Run prediction with degradation applied."""
        result = super().predict(features)

        if self.degradation_type == "latency":
            import time
            time.sleep(self.degradation_amount / 1000)
            result.latency_ms += self.degradation_amount

        elif self.degradation_type == "drop":
            if np.random.random() < self.degradation_amount:
                result.value = None
                result.is_null = True

        elif self.degradation_type == "noise":
            if result.value is not None:
                noise = np.random.normal(0, self.degradation_amount * abs(result.value))
                result.value = float(result.value + noise)

        elif self.degradation_type == "combined":
            null_rate = self.degradation_amount * 0.5 / 100.0
            if np.random.random() < null_rate:
                result.value = None
                result.is_null = True
            else:
                import time
                latency_add_ms = self.degradation_amount
                time.sleep(latency_add_ms / 1000.0)
                result.latency_ms += latency_add_ms

        return result
