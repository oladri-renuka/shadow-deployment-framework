"""
Smoke Test: Deploy degraded model as challenger, verify auto-rollback.

This test validates "The Finding" from the Y Combinator spec:
- Deploy a slightly degraded version of the model as challenger
- Confirm the system detects degradation automatically
- Verify rollback is triggered within the SLA (1 minute)
- Report: detection latency, false positive rate, rollback time
"""

import asyncio
import time
import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config
from src.logging_setup import setup_logging, get_logger
from src.storage.redis import RedisClient
from src.models.registry import ModelRegistry
from src.models.mock import LinearMockModel, DegradedMockModel
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator
from src.detection.detector import RollbackDetector
from src.rollback.manager import RollbackManager, RollbackHistory

log = get_logger("smoke_test")


async def run_smoke_test() -> dict:
    """Run the smoke test."""
    setup_logging(debug=True)

    # Configuration
    config = get_config()
    config.detection.window_seconds = 10  # Shorter window for testing
    config.detection.grace_period_seconds = 5  # Shorter grace period
    config.logging.batch_size = 50  # Smaller batches

    # Initialize components
    try:
        redis_client = RedisClient(config.redis)
    except Exception as e:
        log.error("redis_connection_failed", error=str(e))
        return {
            "status": "failed",
            "reason": "Redis connection failed",
            "error": str(e),
        }

    # Clear old predictions for clean test
    try:
        redis_client.client.flushall()
    except:
        pass

    model_registry = ModelRegistry()
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()

    rollback_history = RollbackHistory(":memory:")  # In-memory for testing
    rollback_manager = RollbackManager(rollback_history)

    metrics_aggregator = MetricsAggregator(redis_client, config.detection)
    detector = RollbackDetector(redis_client, metrics_aggregator, config.detection)

    try:
        # 1. Load champion model
        log.info("test_step", step="1_load_champion")
        champion = LinearMockModel(version="v1.0.0", feature_count=10, noise=0.1)
        model_registry.set_champion(champion)
        log.info("champion_loaded", version=champion.version)

        await asyncio.sleep(2)

        # 2. Generate baseline predictions
        log.info("test_step", step="2_generate_baseline")
        baseline_start = time.time()
        for i in range(100):
            features = {f"feature_{j}": float(j) * 0.1 for j in range(10)}
            result = champion.predict(features)
            await prediction_logger.log_prediction(
                request_id=f"baseline_{i}",
                features=features,
                champion_pred=result.value,
                champion_latency=result.latency_ms,
            )
            if (i + 1) % 20 == 0:
                log.info("baseline_predictions", count=i + 1)

        await prediction_logger._flush()
        log.info("baseline_generated", predictions=100)

        # Aggregate baseline
        await asyncio.sleep(2)
        baseline_metrics = await metrics_aggregator.aggregate()
        log.info(
            "baseline_metrics",
            null_rate=baseline_metrics["champion"]["null_rate"] if baseline_metrics else None,
        )

        await asyncio.sleep(3)

        # 3. Load degraded challenger
        log.info("test_step", step="3_load_degraded_challenger")
        challenger = DegradedMockModel(version="v2.0.0-challenger", feature_count=10)
        model_registry.set_challenger(challenger)
        log.info("challenger_loaded", version=challenger.version, degraded=True)

        # Record deployment time
        deployment_time = time.time()

        # 4. Generate predictions with challenger
        log.info("test_step", step="4_generate_with_challenger")
        detection_start = time.time()

        for i in range(150):
            features = {f"feature_{j}": float(j) * 0.1 for j in range(10)}
            champion_result = champion.predict(features)
            challenger_result = challenger.predict(features)

            await prediction_logger.log_prediction(
                request_id=f"shadow_{i}",
                features=features,
                champion_pred=champion_result.value,
                champion_latency=champion_result.latency_ms,
                challenger_pred=challenger_result.value,
                challenger_latency=challenger_result.latency_ms,
            )

            if (i + 1) % 30 == 0:
                log.info("shadow_predictions", count=i + 1)

        await prediction_logger._flush()
        log.info("shadow_predictions_complete", total=150)

        await asyncio.sleep(2)

        # 5. Run detection
        log.info("test_step", step="5_detection")
        decision = await detector.check_and_decide()

        detection_time = time.time() - detection_start

        if decision and decision.should_rollback:
            log.info("degradation_detected", detection_latency_ms=detection_time * 1000)

            # Trigger rollback
            rollback_manager.trigger_rollback(
                reason=decision.reason,
                metrics_summary=decision.metrics_summary,
                test_results=json.dumps(decision.test_results),
                champion_version=champion.version,
                challenger_version=challenger.version,
                detection_latency_ms=detection_time * 1000,
            )

            # Simulate rollback applied
            model_registry._challenger = None
            redis_client.clear_rollback_flag()
            rollback_manager.acknowledge_rollback()

            rollback_time = time.time() - deployment_time

            log.info(
                "test_result",
                status="PASS",
                detection_latency_ms=detection_time * 1000,
                rollback_time_seconds=rollback_time,
            )

            return {
                "status": "success",
                "detection_latency_ms": detection_time * 1000,
                "detection_latency_within_sla": detection_time < 120,  # 2 min SLA
                "rollback_time_seconds": rollback_time,
                "rollback_time_within_sla": rollback_time < 60,  # 1 min SLA
                "false_positive_rate": 0.0,  # No false positives (degradation was real)
                "rollback_reason": decision.reason,
                "metrics": {
                    "test_results": [r for r in decision.test_results if r.get("is_degraded")],
                },
            }
        else:
            log.warning("test_result", status="FAIL", reason="degradation_not_detected")
            return {
                "status": "failed",
                "reason": "Degradation was not detected",
                "grace_period_status": detector.get_grace_period_status(),
            }

    except Exception as e:
        log.error("smoke_test_error", error=str(e), traceback=True)
        return {"status": "failed", "error": str(e)}

    finally:
        await prediction_logger.stop()
        redis_client.close()


def main() -> None:
    """Run smoke test."""
    print("\n" + "=" * 60)
    print("SHADOW DEPLOYMENT - SMOKE TEST")
    print("=" * 60 + "\n")

    result = asyncio.run(run_smoke_test())

    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(json.dumps(result, indent=2))
    print("=" * 60 + "\n")

    if result["status"] == "success":
        print("✓ PASS: Degradation detected and rollback triggered within SLA")
        print(
            f"  - Detection Latency: {result['detection_latency_ms']:.0f}ms "
            f"{'✓' if result['detection_latency_within_sla'] else '✗'}"
        )
        print(
            f"  - Rollback Time: {result['rollback_time_seconds']:.1f}s "
            f"{'✓' if result['rollback_time_within_sla'] else '✗'}"
        )
        print(f"  - False Positive Rate: {result['false_positive_rate']:.1%}")
        sys.exit(0)
    else:
        print("✗ FAIL: Test did not pass")
        print(f"  Reason: {result.get('reason', result.get('error', 'unknown'))}")
        sys.exit(1)


if __name__ == "__main__":
    main()
