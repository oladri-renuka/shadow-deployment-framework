import redis
import json
from typing import Optional, Any, List
from datetime import datetime, timedelta
from ..config import RedisConfig
from ..logging_setup import get_logger

log = get_logger("redis_storage")


class RedisClient:
    """Redis connection pool and helper methods."""

    def __init__(self, config: RedisConfig):
        self.config = config
        self.client = redis.from_url(
            config.url,
            socket_connect_timeout=config.timeout,
            socket_keepalive=True,
            max_connections=config.max_connections,
        )
        # Test connection
        try:
            self.client.ping()
            log.info("redis_connected", url=config.url)
        except Exception as e:
            log.error("redis_connection_failed", error=str(e), url=config.url)
            raise

    def health_check(self) -> bool:
        """Check if Redis is healthy."""
        try:
            self.client.ping()
            return True
        except Exception as e:
            log.warning("redis_health_check_failed", error=str(e))
            return False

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
        """Store prediction data in Redis."""
        try:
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

            self.client.setex(
                key,
                timedelta(hours=ttl_hours),
                json.dumps(data),
            )
            return True
        except Exception as e:
            log.warning("set_prediction_failed", request_id=request_id, error=str(e))
            return False

    def get_prediction(self, request_id: str) -> Optional[dict]:
        """Retrieve prediction data."""
        try:
            key = f"pred:{request_id}"
            data = self.client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            log.warning("get_prediction_failed", request_id=request_id, error=str(e))
            return None

    def get_recent_predictions(self, limit: int = 1000) -> List[dict]:
        """Fetch recent predictions (returns up to limit)."""
        try:
            keys = self.client.keys("pred:*")[-limit:]
            predictions = []
            for key in keys:
                data = self.client.get(key)
                if data:
                    predictions.append(json.loads(data))
            return predictions
        except Exception as e:
            log.warning("get_recent_predictions_failed", error=str(e))
            return []

    def set_rollback_flag(self, reason: str, metrics_summary: str) -> bool:
        """Set rollback flag (triggers server to stop challenger)."""
        try:
            key = "rollback:flag"
            data = {
                "timestamp": datetime.utcnow().isoformat(),
                "reason": reason,
                "metrics_summary": metrics_summary,
            }
            # Set with 5 min TTL (auto-clear if not consumed)
            self.client.setex(key, 300, json.dumps(data))
            log.info("rollback_flag_set", reason=reason)
            return True
        except Exception as e:
            log.error("set_rollback_flag_failed", error=str(e))
            return False

    def get_rollback_flag(self) -> Optional[dict]:
        """Check if rollback is needed."""
        try:
            key = "rollback:flag"
            data = self.client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            log.warning("get_rollback_flag_failed", error=str(e))
            return None

    def clear_rollback_flag(self) -> bool:
        """Clear rollback flag after processing."""
        try:
            self.client.delete("rollback:flag")
            return True
        except Exception as e:
            log.warning("clear_rollback_flag_failed", error=str(e))
            return False

    def set_metrics(self, window_key: str, metrics: dict, ttl_hours: int = 24) -> bool:
        """Store aggregated metrics."""
        try:
            key = f"metrics:{window_key}"
            self.client.setex(
                key,
                timedelta(hours=ttl_hours),
                json.dumps(metrics),
            )
            return True
        except Exception as e:
            log.warning("set_metrics_failed", window_key=window_key, error=str(e))
            return False

    def get_metrics(self, window_key: str) -> Optional[dict]:
        """Retrieve metrics."""
        try:
            key = f"metrics:{window_key}"
            data = self.client.get(key)
            if data:
                return json.loads(data)
            return None
        except Exception as e:
            log.warning("get_metrics_failed", window_key=window_key, error=str(e))
            return None

    def close(self) -> None:
        """Close Redis connection."""
        try:
            self.client.close()
            log.info("redis_closed")
        except Exception as e:
            log.warning("redis_close_failed", error=str(e))
