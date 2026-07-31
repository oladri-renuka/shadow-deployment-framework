"""
In-memory mock Redis for testing (no async issues).
Implements just enough of RedisClient interface for testing.
"""

import json
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from ..logging_setup import get_logger

log = get_logger("mock_redis")


class MockRedisClient:
    """In-memory Redis mock for integration testing."""

    def __init__(self, _config=None):
        """Initialize mock Redis store."""
        self.store: Dict[str, str] = {}
        self.ttls: Dict[str, datetime] = {}
        self.access_count = 0

    def health_check(self) -> bool:
        """Always healthy (it's in-memory)."""
        return True

    def set_prediction(
        self,
        request_id: str,
        champion_pred: Any,
        challenger_pred: Any,
        champion_latency: float,
        challenger_latency: float,
        features_hash: str,
        ttl_hours: int = 24,
    ) -> bool:
        """Store prediction."""
        key = f"pred:{request_id}"
        data = {
            "request_id": request_id,
            "timestamp": datetime.utcnow().isoformat(),
            "champion_pred": str(champion_pred) if champion_pred is not None else None,
            "challenger_pred": str(challenger_pred) if challenger_pred is not None else None,
            "champion_latency_ms": champion_latency,
            "challenger_latency_ms": challenger_latency,
            "features_hash": features_hash,
        }
        self.store[key] = json.dumps(data)
        self.ttls[key] = datetime.utcnow() + timedelta(hours=ttl_hours)
        self.access_count += 1
        log.debug("prediction_stored", key=key, challenger_pred=challenger_pred, challenger_latency_ms=challenger_latency)
        return True

    def get_prediction(self, request_id: str) -> Optional[dict]:
        """Retrieve prediction."""
        key = f"pred:{request_id}"
        if key in self.store and self._not_expired(key):
            return json.loads(self.store[key])
        return None

    def get_recent_predictions(self, limit: int = 1000) -> List[dict]:
        """Fetch recent predictions."""
        # Filter expired, sort by insertion order (simplified)
        predictions = []
        pred_keys = [k for k in sorted(self.store.keys()) if k.startswith("pred:")][-limit:]
        log.debug("get_recent_predictions_keys", count=len(pred_keys), all_keys=len(self.store), limit=limit)
        for key in pred_keys:
            if self._not_expired(key):
                try:
                    pred = json.loads(self.store[key])
                    predictions.append(pred)
                except json.JSONDecodeError as e:
                    log.error("json_decode_error", key=key, error=str(e))
                    continue
        log.debug("get_recent_predictions_returned", count=len(predictions))
        return predictions

    def set_rollback_flag(self, reason: str, metrics_summary: str) -> bool:
        """Set rollback flag."""
        key = "rollback:flag"
        data = {
            "timestamp": datetime.utcnow().isoformat(),
            "reason": reason,
            "metrics_summary": metrics_summary,
        }
        self.store[key] = json.dumps(data)
        self.ttls[key] = datetime.utcnow() + timedelta(seconds=300)
        return True

    def get_rollback_flag(self) -> Optional[dict]:
        """Check if rollback is needed."""
        key = "rollback:flag"
        if key in self.store and self._not_expired(key):
            return json.loads(self.store[key])
        return None

    def clear_rollback_flag(self) -> bool:
        """Clear rollback flag."""
        key = "rollback:flag"
        if key in self.store:
            del self.store[key]
            if key in self.ttls:
                del self.ttls[key]
        return True

    def set_metrics(self, window_key: str, metrics: dict, ttl_hours: int = 24) -> bool:
        """Store metrics."""
        key = f"metrics:{window_key}"
        self.store[key] = json.dumps(metrics)
        self.ttls[key] = datetime.utcnow() + timedelta(hours=ttl_hours)
        return True

    def get_metrics(self, window_key: str) -> Optional[dict]:
        """Retrieve metrics."""
        key = f"metrics:{window_key}"
        if key in self.store and self._not_expired(key):
            return json.loads(self.store[key])
        return None

    def close(self) -> None:
        """Close connection (no-op for mock)."""
        pass

    def _not_expired(self, key: str) -> bool:
        """Check if key has not expired."""
        if key not in self.ttls:
            return True
        return datetime.utcnow() < self.ttls[key]

    def flush_all(self) -> None:
        """Clear all data."""
        self.store.clear()
        self.ttls.clear()
