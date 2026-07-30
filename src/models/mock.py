import time
import numpy as np
from typing import Any, Dict
from .base import ModelServer, PredictionResult


class LinearMockModel(ModelServer):
    """Fast mock model: random linear combination of features."""

    def __init__(self, version: str, feature_count: int = 10, noise: float = 0.0):
        super().__init__(version, model_type="linear_mock")
        self.feature_count = feature_count
        self.weights = np.random.randn(feature_count)
        self.bias = np.random.randn()
        self.noise = noise  # Gaussian noise to add to predictions

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Linear model: output = sum(weights * features) + noise."""
        start_time = time.time()

        try:
            # Extract feature vector
            feature_vector = np.array(
                [features.get(f"feature_{i}", 0.0) for i in range(self.feature_count)]
            )

            # Forward pass
            prediction = float(np.dot(self.weights, feature_vector) + self.bias)

            # Add noise if configured
            if self.noise > 0:
                prediction += np.random.normal(0, self.noise)

            latency_ms = (time.time() - start_time) * 1000

            self._record_prediction(latency_ms)

            return PredictionResult(
                value=prediction,
                latency_ms=latency_ms,
                metadata={"model_version": self.version, "feature_count": len(feature_vector)},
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


class DegradedMockModel(LinearMockModel):
    """Mock model that's intentionally degraded: adds noise, increases latency."""

    def __init__(self, version: str, feature_count: int = 10):
        super().__init__(version, feature_count, noise=0.5)
        self.degradation_factor = 2.0  # 2x latency

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Add artificial latency to simulate degradation."""
        # Simulate slow model
        time.sleep(0.01 * self.degradation_factor)

        # Call parent and adjust result
        result = super().predict(features)

        # Add more noise to predictions
        if result.value is not None:
            result.value = float(result.value + np.random.normal(0, 1.0))

        return result
