"""
End-to-end integration test with fakeredis (no Redis server needed).
Tests: Champion vs Challenger prediction flow, detection, rollback.
"""

import asyncio
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config
from src.logging_setup import setup_logging, get_logger
from src.storage.mock_redis import MockRedisClient
from src.models.registry import ModelRegistry
from src.models.mock import LinearMockModel, DegradedMockModel
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator
from src.detection.detector import RollbackDetector
from src.rollback.manager import RollbackManager, RollbackHistory

log = get_logger("integration_test")




async def run_integration_test() -> dict:
    """Full end-to-end test: prediction → logging → aggregation → detection."""
    setup_logging(debug=False)

    config = get_config()
    config.detection.window_seconds = 5  # Short window for test
    config.detection.grace_period_seconds = 2  # Short grace period
    config.logging.batch_size = 50

    # Initialize with mock Redis (in-memory, no async issues)
    redis_client = MockRedisClient(config)

    model_registry = ModelRegistry()
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()

    metrics_aggregator = MetricsAggregator(redis_client, config.detection)
    rollback_history = RollbackHistory(":memory:")
    rollback_manager = RollbackManager(rollback_history)
    detector = RollbackDetector(redis_client, metrics_aggregator, config.detection)

    try:
        log.info("test_phase", phase="1_load_champion")
        champion = LinearMockModel(version="v1.0.0", feature_count=5, noise=0.05)
        model_registry.set_champion(champion)

        await asyncio.sleep(1)

        log.info("test_phase", phase="2_baseline_predictions")
        # Generate baseline
        for i in range(80):
            features = {f"feature_{j}": float(j) * 0.2 for j in range(5)}
            result = champion.predict(features)
            await prediction_logger.log_prediction(
                request_id=f"base_{i}",
                features=features,
                champion_pred=result.value,
                champion_latency=result.latency_ms,
            )

        await prediction_logger._flush()
        await asyncio.sleep(1)

        # Aggregate baseline
        baseline_metrics = await metrics_aggregator.aggregate()
        if baseline_metrics:
            log.info(
                "baseline_complete",
                predictions=baseline_metrics.get("total_predictions", 0),
                null_rate=baseline_metrics["champion"].get("null_rate", 0),
            )

        await asyncio.sleep(2)  # Let grace period elapse

        log.info("test_phase", phase="3_load_degraded_challenger")
        challenger = DegradedMockModel(version="v2.0.0", feature_count=5)
        model_registry.set_challenger(challenger)
        deployment_time = datetime.utcnow()

        log.info("test_phase", phase="4_shadow_predictions")
        # Generate shadow predictions with challenger
        for i in range(120):
            features = {f"feature_{j}": float(j) * 0.2 for j in range(5)}
            champ_result = champion.predict(features)
            chal_result = challenger.predict(features)

            await prediction_logger.log_prediction(
                request_id=f"shadow_{i}",
                features=features,
                champion_pred=champ_result.value,
                champion_latency=champ_result.latency_ms,
                challenger_pred=chal_result.value,
                challenger_latency=chal_result.latency_ms,
            )

        await prediction_logger._flush()
        await asyncio.sleep(1)

        log.info("test_phase", phase="5_run_detection")
        # Run detection
        detection_start = datetime.utcnow()
        decision = await detector.check_and_decide()
        detection_elapsed = (datetime.utcnow() - detection_start).total_seconds()

        if decision and decision.should_rollback:
            log.info(
                "degradation_detected",
                reason=decision.reason,
                detection_latency_s=detection_elapsed,
            )

            # Check rollback flag was set
            rollback_flag = redis_client.get_rollback_flag()
            if not rollback_flag:
                return {
                    "status": "failed",
                    "reason": "Degradation detected but rollback flag not set",
                }

            # Simulate rollback
            model_registry._challenger = None
            redis_client.clear_rollback_flag()
            rollback_manager.acknowledge_rollback()

            total_time = (datetime.utcnow() - deployment_time).total_seconds()

            log.info(
                "test_result",
                status="PASS",
                total_time_s=total_time,
                detection_latency_s=detection_elapsed,
            )

            # Analyze detection
            failed_tests = [
                r.get("test", "unknown")
                for r in decision.test_results
                if r.get("is_degraded") or r.get("is_significant")
            ]

            return {
                "status": "success",
                "total_time_seconds": total_time,
                "detection_latency_seconds": detection_elapsed,
                "grace_period_seconds": config.detection.grace_period_seconds,
                "degradation_detected": True,
                "failed_tests": failed_tests,
                "rollback_applied": True,
                "test_results": {
                    r["test"]: {
                        "p_value": r.get("p_value"),
                        "is_significant": r.get("is_significant"),
                        "is_degraded": r.get("is_degraded"),
                    }
                    for r in decision.test_results
                    if "test" in r
                },
            }
        else:
            return {
                "status": "failed",
                "reason": "Degradation not detected",
                "grace_period_status": detector.get_grace_period_status(),
            }

    except Exception as e:
        log.error("test_error", error=str(e), traceback=True)
        return {"status": "failed", "error": str(e)}

    finally:
        await prediction_logger.stop()


async def main():
    """Run integration test."""
    print("\n" + "=" * 70)
    print("INTEGRATION TEST: End-to-End Shadow Deployment")
    print("=" * 70 + "\n")

    result = await run_integration_test()

    print("\nTEST RESULTS")
    print("=" * 70)

    if result["status"] == "success":
        print("✓ PASS: Full end-to-end flow validated\n")
        print(f"  Degradation Detected: {result['degradation_detected']}")
        print(f"  Failed Tests: {', '.join(result['failed_tests'])}")
        print(f"  Detection Latency: {result['detection_latency_seconds']:.2f}s")
        print(f"  Total Time (deployment → rollback): {result['total_time_seconds']:.2f}s")
        print(f"  Rollback Applied: {result['rollback_applied']}")
        print("\n  Test Result Details:")
        for test_name, test_result in result["test_results"].items():
            print(
                f"    {test_name}:"
                f" p={test_result['p_value']:.4f},"
                f" significant={test_result['is_significant']},"
                f" degraded={test_result['is_degraded']}"
            )
        return 0
    else:
        print("✗ FAIL: Integration test failed\n")
        print(f"  Reason: {result.get('reason', result.get('error', 'Unknown'))}")
        if "grace_period_status" in result:
            print(f"  Grace Period Status: {result['grace_period_status']}")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    print("=" * 70 + "\n")
    sys.exit(exit_code)
