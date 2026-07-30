import asyncio
import uuid
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from .config import get_config
from .logging_setup import setup_logging, get_logger
from .storage.redis import RedisClient
from .models.registry import ModelRegistry
from .models.mock import LinearMockModel, DegradedMockModel
from .logging.prediction_logger import PredictionLogger
from .metrics.aggregator import MetricsAggregator
from .detection.detector import RollbackDetector
from .rollback.manager import RollbackManager, RollbackHistory

log = get_logger("server")

# Global state
config = get_config()
redis_client: Optional[RedisClient] = None
model_registry: Optional[ModelRegistry] = None
prediction_logger: Optional[PredictionLogger] = None
metrics_aggregator: Optional[MetricsAggregator] = None
detector: Optional[RollbackDetector] = None
rollback_manager: Optional[RollbackManager] = None

app = FastAPI(title="Shadow Deployment Framework")


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize all components."""
    global redis_client, model_registry, prediction_logger, metrics_aggregator, detector, rollback_manager

    setup_logging(debug=config.debug)
    log.info("server_startup", env=config.env)

    # Redis
    redis_client = RedisClient(config.redis)

    # Models
    model_registry = ModelRegistry()
    champion = LinearMockModel(version="v1.0.0", feature_count=10)
    model_registry.set_champion(champion)
    log.info("champion_loaded", version=champion.version)

    # Logging
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()

    # Metrics
    metrics_aggregator = MetricsAggregator(redis_client, config.detection)

    # Detection
    detector = RollbackDetector(redis_client, metrics_aggregator, config.detection)

    # Rollback
    rollback_history = RollbackHistory("rollback_history.db")
    rollback_manager = RollbackManager(rollback_history)

    # Start background tasks
    asyncio.create_task(metrics_loop())
    asyncio.create_task(detector_loop())
    asyncio.create_task(rollback_check_loop())

    log.info("server_ready")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Cleanup on shutdown."""
    log.info("server_shutdown")

    if prediction_logger:
        await prediction_logger.stop()

    if redis_client:
        redis_client.close()


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Health check endpoint."""
    if not redis_client:
        return {"status": "initializing"}

    redis_healthy = redis_client.health_check()

    # Detect if detection capability is online
    detection_online = redis_healthy and model_registry.has_challenger()

    status = "healthy"
    if not redis_healthy:
        status = "degraded"
        log.warning("health_check_failed", reason="Redis unavailable")
    if not detection_online and model_registry.has_challenger():
        status = "degraded"
        log.warning("health_check_failed", reason="Detection offline - Redis unavailable")

    return {
        "status": status,
        "redis": "ok" if redis_healthy else "error",
        "detection_online": detection_online,
        "champion_loaded": model_registry.get_champion() is not None,
        "challenger_loaded": model_registry.has_challenger(),
    }


@app.get("/status")
async def get_status() -> Dict[str, Any]:
    """Get deployment status."""
    if not model_registry:
        raise HTTPException(status_code=503, detail="Service not ready")

    return {
        **model_registry.get_state(),
        "detector": detector.get_grace_period_status() if detector else None,
        "rollback": rollback_manager.get_status() if rollback_manager else None,
    }


@app.post("/predict")
async def predict(features: Dict[str, float]) -> Dict[str, Any]:
    """
    Serve champion prediction, shadow challenger.
    Non-blocking: user only waits for champion model.

    FAILURE MODE: If Redis is down:
    - Prediction still served (champion-only)
    - Logging silently drops (fire-and-forget, no user-facing error)
    - Detection capability offline (logged in health check)
    """
    if not model_registry or not model_registry.get_champion():
        raise HTTPException(status_code=503, detail="Champion model not loaded")

    request_id = str(uuid.uuid4())
    champion = model_registry.get_champion()
    challenger = model_registry.get_challenger()

    # Check Redis health (don't block on it)
    redis_healthy = redis_client.health_check() if redis_client else False
    if not redis_healthy:
        log.warning("DETECTION_OFFLINE", reason="Redis unavailable")

    # Run champion (synchronous, user waits)
    champion_result = champion.predict(features)

    # Run challenger in background (non-blocking)
    challenger_result = None
    if challenger:
        challenger_result = challenger.predict(features)

        # Log both predictions asynchronously
        # If Redis is down, this silently fails (fire-and-forget)
        if prediction_logger:
            asyncio.create_task(
                prediction_logger.log_prediction(
                    request_id=request_id,
                    features=features,
                    champion_pred=champion_result.value,
                    champion_latency=champion_result.latency_ms,
                    challenger_pred=challenger_result.value,
                    challenger_latency=challenger_result.latency_ms,
                )
            )
    else:
        # Only champion
        if prediction_logger:
            asyncio.create_task(
                prediction_logger.log_prediction(
                    request_id=request_id,
                    features=features,
                    champion_pred=champion_result.value,
                    champion_latency=champion_result.latency_ms,
                )
            )

    return {
        "request_id": request_id,
        "prediction": champion_result.value,
        "latency_ms": champion_result.latency_ms,
        "model_version": champion.version,
        "is_null": champion_result.is_null,
        "redis_healthy": redis_client.health_check() if redis_client else False,
    }


@app.post("/models/load-challenger")
async def load_challenger(version: str, degraded: bool = False) -> Dict[str, str]:
    """Load a new challenger model."""
    if not model_registry:
        raise HTTPException(status_code=503, detail="Service not ready")

    try:
        if degraded:
            challenger = DegradedMockModel(version=version)
        else:
            challenger = LinearMockModel(version=version)

        model_registry.set_challenger(challenger)
        log.info("challenger_loaded", version=version, degraded=degraded)

        return {"status": "ok", "challenger_version": version}
    except Exception as e:
        log.error("load_challenger_failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/promote-challenger")
async def promote_challenger() -> Dict[str, str]:
    """Promote challenger to champion."""
    if not model_registry:
        raise HTTPException(status_code=503, detail="Service not ready")

    if model_registry.promote_challenger():
        return {"status": "ok"}
    else:
        raise HTTPException(status_code=400, detail="No challenger loaded")


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Get current metrics comparison."""
    if not metrics_aggregator:
        raise HTTPException(status_code=503, detail="Service not ready")

    metrics = await metrics_aggregator.aggregate()
    return metrics or {"status": "no_data"}


@app.get("/history")
async def get_rollback_history(limit: int = 100) -> Dict[str, Any]:
    """Get rollback history."""
    if not rollback_manager:
        raise HTTPException(status_code=503, detail="Service not ready")

    history = rollback_manager.history.get_rollback_history(limit)
    return {"history": history, "count": len(history)}


async def metrics_loop() -> None:
    """Periodically aggregate metrics."""
    while True:
        try:
            await asyncio.sleep(config.detection.window_seconds)
            if metrics_aggregator:
                await metrics_aggregator.aggregate()
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.error("metrics_loop_error", error=str(e))


async def detector_loop() -> None:
    """Periodically check for degradation."""
    while True:
        try:
            await asyncio.sleep(config.detection.window_seconds)
            if detector:
                decision = await detector.check_and_decide()
                if decision and decision.should_rollback and rollback_manager:
                    rollback_manager.trigger_rollback(
                        reason=decision.reason,
                        metrics_summary=decision.metrics_summary,
                        test_results=str(decision.test_results),
                    )
        except asyncio.CancelledError:
            break
        except Exception as e:
            log.error("detector_loop_error", error=str(e))


async def rollback_check_loop() -> None:
    """Check for rollback flags in Redis and apply them."""
    while True:
        try:
            await asyncio.sleep(5)  # Poll every 5 seconds

            if not redis_client or not model_registry:
                continue

            rollback_flag = redis_client.get_rollback_flag()
            if rollback_flag:
                log.warning("rollback_flag_detected", reason=rollback_flag.get("reason"))

                # Stop challenging model
                model_registry._challenger = None

                # Clear flag
                redis_client.clear_rollback_flag()

                if rollback_manager:
                    rollback_manager.acknowledge_rollback()

                log.info("rollback_applied")

        except asyncio.CancelledError:
            break
        except Exception as e:
            log.error("rollback_check_loop_error", error=str(e))


def main() -> None:
    """Run the server."""
    uvicorn.run(
        app,
        host=config.server.host,
        port=config.server.port,
        workers=1,  # Single worker for testing; use gunicorn for prod
    )


if __name__ == "__main__":
    main()
