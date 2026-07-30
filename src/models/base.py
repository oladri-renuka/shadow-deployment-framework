from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class ModelMetadata:
    version: str
    model_type: str
    loaded_at: datetime
    feature_count: int
    last_prediction_at: Optional[datetime] = None
    total_predictions: int = 0


@dataclass
class PredictionResult:
    value: Any
    latency_ms: float
    metadata: Dict[str, Any]
    is_null: bool = False


class ModelServer(ABC):
    """Abstract base class for model serving."""

    def __init__(self, version: str, model_type: str = "unknown"):
        self.version = version
        self.model_type = model_type
        self.loaded_at = datetime.utcnow()
        self.total_predictions = 0
        self.last_prediction_at: Optional[datetime] = None

    @abstractmethod
    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Run inference on features. Must return PredictionResult with latency."""
        pass

    @property
    def metadata(self) -> ModelMetadata:
        """Get model metadata."""
        return ModelMetadata(
            version=self.version,
            model_type=self.model_type,
            loaded_at=self.loaded_at,
            feature_count=self._get_feature_count(),
            last_prediction_at=self.last_prediction_at,
            total_predictions=self.total_predictions,
        )

    @abstractmethod
    def _get_feature_count(self) -> int:
        """Return number of input features."""
        pass

    def _record_prediction(self, latency_ms: float) -> None:
        """Record prediction metadata."""
        self.total_predictions += 1
        self.last_prediction_at = datetime.utcnow()
