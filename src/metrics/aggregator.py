import numpy as np
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from dataclasses import asdict
from ..storage.redis import RedisClient
from ..config import DetectionConfig
from ..logging_setup import get_logger

log = get_logger("metrics_aggregator")


class Metrics:
    """Container for aggregated metrics."""

    def __init__(self):
        # Latency metrics (ms)
        self.champion_latencies: List[float] = []
        self.challenger_latencies: List[float] = []

        # Prediction metrics
        self.champion_predictions: List[float] = []
        self.challenger_predictions: List[float] = []

        # Null/error counts
        self.champion_nulls: int = 0
        self.challenger_nulls: int = 0
        self.total_predictions: int = 0
        self.shadow_predictions: int = 0  # Track only shadow phase (with challenger)

    def add(
        self,
        champion_pred: Optional[float],
        challenger_pred: Optional[float],
        champion_latency: float,
        challenger_latency: float,
    ) -> None:
        """Add a prediction to metrics."""
        self.total_predictions += 1

        # Latency
        self.champion_latencies.append(champion_latency)

        # Only count predictions in shadow phase (where challenger_latency > 0)
        # Baseline predictions have challenger_latency=0 or not logged
        has_challenger = challenger_latency > 0

        # Predictions
        if champion_pred is not None:
            self.champion_predictions.append(champion_pred)
        else:
            self.champion_nulls += 1

        if has_challenger:
            self.shadow_predictions += 1
            self.challenger_latencies.append(challenger_latency)
            if challenger_pred is not None:
                self.challenger_predictions.append(challenger_pred)
            else:
                self.challenger_nulls += 1

    def compute(self, percentiles: List[int] = [50, 95, 99]) -> Dict[str, Any]:
        """Compute aggregated statistics."""
        if self.total_predictions == 0:
            log.warning("compute_called_on_empty_metrics")
            return {"status": "empty"}

        def latency_stats(latencies: List[float]) -> Dict[str, float]:
            if not latencies:
                return {}
            arr = np.array(latencies)
            return {
                "mean_ms": float(np.mean(arr)),
                "std_ms": float(np.std(arr)),
                "min_ms": float(np.min(arr)),
                "max_ms": float(np.max(arr)),
                **{f"p{p}": float(np.percentile(arr, p)) for p in percentiles},
            }

        def prediction_stats(preds: List[float]) -> Dict[str, float]:
            if not preds:
                return {}
            arr = np.array(preds)
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "median": float(np.median(arr)),
            }

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "total_predictions": self.total_predictions,
            "champion": {
                "latency": latency_stats(self.champion_latencies),
                "predictions": prediction_stats(self.champion_predictions),
                "null_count": self.champion_nulls,
                "null_rate": self.champion_nulls / self.total_predictions,
                "prediction_count": len(self.champion_predictions),
            },
            "challenger": {
                "latency": latency_stats(self.challenger_latencies),
                "predictions": prediction_stats(self.challenger_predictions),
                "null_count": self.challenger_nulls,
                "null_rate": self.challenger_nulls / self.shadow_predictions if self.shadow_predictions > 0 else 0,
                "prediction_count": len(self.challenger_predictions),
            },
        }


class MetricsAggregator:
    """Aggregates predictions into metrics every window_seconds."""

    def __init__(self, redis_client: RedisClient, config: DetectionConfig):
        self.redis = redis_client
        self.config = config
        self.last_aggregation_time: Optional[datetime] = None

    async def aggregate(self) -> Optional[Dict[str, Any]]:
        """Fetch recent predictions and compute metrics."""
        try:
            log.info("aggregate_called")
            predictions = self.redis.get_recent_predictions(limit=10000)

            log.info("predictions_fetched", count=len(predictions) if predictions else 0)

            if not predictions:
                log.info("no_predictions_to_aggregate")
                return None

            # Parse and aggregate
            metrics = Metrics()
            for pred in predictions:
                try:
                    champion_pred = (
                        float(pred["champion_pred"]) if pred["champion_pred"] else None
                    )
                    challenger_pred = (
                        float(pred["challenger_pred"]) if pred["challenger_pred"] else None
                    )

                    metrics.add(
                        champion_pred=champion_pred,
                        challenger_pred=challenger_pred,
                        champion_latency=float(pred["champion_latency_ms"]),
                        challenger_latency=float(pred["challenger_latency_ms"]),
                    )
                except (ValueError, TypeError):
                    continue

            result = metrics.compute(self.config.latency_percentiles)
            self.last_aggregation_time = datetime.utcnow()

            # Store in Redis
            window_key = self.last_aggregation_time.strftime("%Y%m%d_%H%M%S")
            self.redis.set_metrics(window_key, result, ttl_hours=self.config.window_seconds // 3600)

            log.info("metrics_aggregated", count=metrics.total_predictions, window_key=window_key)
            return result

        except Exception as e:
            log.error("aggregation_failed", error=str(e))
            return None
