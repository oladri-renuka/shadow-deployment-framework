import asyncio
import hashlib
from typing import Any, Dict, Optional
from datetime import datetime
from ..storage.redis import RedisClient
from ..config import LoggingConfig
from ..logging_setup import get_logger

log = get_logger("prediction_logger")


class PredictionLogger:
    """Async prediction logger. Doesn't block user requests."""

    def __init__(self, redis_client: RedisClient, config: LoggingConfig):
        self.redis = redis_client
        self.config = config
        self.buffer: Dict[str, Any] = {}
        self.buffer_size = 0
        self._flush_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        """Start background flush task."""
        self._flush_task = asyncio.create_task(self._flush_loop())
        log.info("prediction_logger_started")

    async def stop(self) -> None:
        """Stop logger and flush remaining predictions."""
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass

        # Flush remaining
        await self._flush()
        log.info("prediction_logger_stopped")

    async def log_prediction(
        self,
        request_id: str,
        features: Dict[str, Any],
        champion_pred: Any,
        champion_latency: float,
        challenger_pred: Optional[Any] = None,
        challenger_latency: Optional[float] = None,
    ) -> None:
        """Queue prediction for logging (non-blocking)."""
        # Features hash for deduplication/debugging
        features_str = str(sorted(features.items()))
        features_hash = hashlib.sha256(features_str.encode()).hexdigest()[:8]

        prediction = {
            "request_id": request_id,
            "champion_pred": champion_pred,
            "challenger_pred": challenger_pred,
            "champion_latency": champion_latency,
            "challenger_latency": challenger_latency,
            "features_hash": features_hash,
            "timestamp": datetime.utcnow().isoformat(),
        }

        self.buffer[request_id] = prediction
        self.buffer_size += 1

        # Flush if buffer full
        if self.buffer_size >= self.config.batch_size:
            await self._flush()

    async def _flush(self) -> None:
        """Flush buffer to Redis."""
        if not self.buffer:
            return

        try:
            batch = dict(self.buffer)  # Copy current buffer
            self.buffer.clear()
            self.buffer_size = 0

            for request_id, pred in batch.items():
                self.redis.set_prediction(
                    request_id=request_id,
                    champion_pred=pred["champion_pred"],
                    challenger_pred=pred["challenger_pred"],
                    champion_latency=pred["champion_latency"],
                    challenger_latency=pred["challenger_latency"] or 0.0,
                    features_hash=pred["features_hash"],
                    ttl_hours=self.config.retention_hours,
                )

            log.debug("predictions_flushed", count=len(batch))
        except Exception as e:
            log.error("flush_failed", error=str(e), buffer_size=self.buffer_size)
            # Re-add to buffer for retry
            for request_id, pred in batch.items():
                self.buffer[request_id] = pred
                self.buffer_size += 1

    async def _flush_loop(self) -> None:
        """Periodically flush buffer."""
        interval = self.config.flush_interval_ms / 1000.0
        while True:
            try:
                await asyncio.sleep(interval)
                await self._flush()
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error("flush_loop_error", error=str(e))
