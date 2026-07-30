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
    """Mock model with realistic degradation patterns."""

    def __init__(self, version: str, feature_count: int = 10, degradation_type: str = "error_rate"):
        """
        Args:
            degradation_type: How the model is degraded
              - 'error_rate': Increase null predictions (10% of requests fail)
              - 'accuracy_loss': Add prediction noise (bigger errors)
              - 'latency': Slower inference (3x)
              - 'combined': Mix of all above (realistic scenario)
        """
        super().__init__(version, feature_count, noise=0.2)
        self.degradation_type = degradation_type

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Predict with degradation."""
        start_time = time.time()

        try:
            # Extract features
            feature_vector = np.array(
                [features.get(f"feature_{i}", 0.0) for i in range(self.feature_count)]
            )

            # Simulate error/crash (10% of requests)
            if self.degradation_type in ["error_rate", "combined"]:
                if np.random.random() < 0.10:  # 10% error rate
                    latency_ms = (time.time() - start_time) * 1000
                    self._record_prediction(latency_ms)
                    return PredictionResult(
                        value=None,
                        latency_ms=latency_ms,
                        metadata={"error": "model_error"},
                        is_null=True,
                    )

            # Forward pass with increased noise
            if self.degradation_type in ["accuracy_loss", "combined"]:
                prediction = float(np.dot(self.weights, feature_vector) + self.bias)
                prediction += np.random.normal(0, 2.0)  # 4x more noise than champion
            else:
                prediction = float(np.dot(self.weights, feature_vector) + self.bias)

            # Simulate latency degradation
            if self.degradation_type in ["latency", "combined"]:
                time.sleep(0.05)  # Add 50ms latency

            latency_ms = (time.time() - start_time) * 1000

            self._record_prediction(latency_ms)

            return PredictionResult(
                value=prediction,
                latency_ms=latency_ms,
                metadata={"model_version": self.version, "degradation": self.degradation_type},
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
