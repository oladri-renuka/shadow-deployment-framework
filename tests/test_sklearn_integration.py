"""
Integration test with real scikit-learn model.
Creates synthetic dataset, trains model, tests shadow deployment.
"""

import asyncio
import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import make_regression

from src.logging_setup import setup_logging, get_logger
from src.storage.mock_redis import MockRedisClient
from src.models.registry import ModelRegistry
from src.models.sklearn_wrapper import SklearnModelServer, create_degraded_sklearn_model
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator
from src.detection.detector import RollbackDetector
from src.rollback.manager import RollbackManager, RollbackHistory

log = get_logger("sklearn_integration_test")


async def run_sklearn_test() -> dict:
    """Test shadow deployment with real sklearn model."""
    setup_logging(debug=False)

    # Create training data
    print("\n1. Training models...")
    X_train, y_train = make_regression(n_samples=200, n_features=10, noise=10, random_state=42)

    # Train champion model
    champion_model = RandomForestRegressor(n_estimators=50, random_state=42)
    champion_model.fit(X_train, y_train)

    # Train degraded challenger (fewer trees, less data)
    X_train_small = X_train[:100]
    y_train_small = y_train[:100]
    challenger_model = RandomForestRegressor(n_estimators=5, random_state=42)
    challenger_model.fit(X_train_small, y_train_small)

    print("   ✓ Models trained")

    # Initialize system
    from src.config import get_config

    config = get_config()
    config.detection.window_seconds = 5
    config.detection.grace_period_seconds = 2
    config.logging.batch_size = 50

    redis_client = MockRedisClient(config)
    model_registry = ModelRegistry()
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()

    metrics_aggregator = MetricsAggregator(redis_client, config.detection)
    rollback_history = RollbackHistory(":memory:")
    rollback_manager = RollbackManager(rollback_history)
    detector = RollbackDetector(redis_client, metrics_aggregator, config.detection)

    try:
        # Load champion
        print("2. Loading champion model...")
        champion = SklearnModelServer(version="rf_v1.0", model=champion_model, feature_count=10)
        model_registry.set_champion(champion)
        print("   ✓ Champion loaded (RandomForestRegressor, 50 trees, full dataset)")

        await asyncio.sleep(1)

        # Generate baseline predictions
        print("3. Generating baseline predictions (80)...")
        X_test, _ = make_regression(n_samples=80, n_features=10, noise=10, random_state=99)

        for i in range(80):
            features = {f"feature_{j}": float(X_test[i, j]) for j in range(10)}
            result = champion.predict(features)
            await prediction_logger.log_prediction(
                request_id=f"base_{i}",
                features=features,
                champion_pred=result.value,
                champion_latency=result.latency_ms,
            )

        await prediction_logger._flush()
        await asyncio.sleep(1)

        baseline_metrics = await metrics_aggregator.aggregate()
        if baseline_metrics:
            print(
                f"   ✓ Baseline: {baseline_metrics.get('total_predictions', 0)} preds, "
                f"latency p99={baseline_metrics['champion']['latency'].get('p99', 0):.2f}ms"
            )

        await asyncio.sleep(2)  # Let grace period elapse

        # Load degraded challenger
        print("4. Loading degraded challenger model...")
        challenger = SklearnModelServer(version="rf_v2.0_degraded", model=challenger_model, feature_count=10)
        model_registry.set_challenger(challenger)
        deployment_time = datetime.utcnow()
        print("   ✓ Challenger loaded (RandomForestRegressor, 5 trees, small dataset)")

        # Generate shadow predictions
        print("5. Generating shadow predictions (120)...")
        X_test2, _ = make_regression(n_samples=120, n_features=10, noise=10, random_state=100)

        for i in range(120):
            features = {f"feature_{j}": float(X_test2[i, j]) for j in range(10)}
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

        print("   ✓ Shadow predictions complete")

        # Run detection
        print("6. Running detection...")
        detection_start = datetime.utcnow()
        decision = await detector.check_and_decide()
        detection_elapsed = (datetime.utcnow() - detection_start).total_seconds()

        if decision and decision.should_rollback:
            print(f"   ✓ Degradation detected in {detection_elapsed:.3f}s")
            print(f"     Reason: {decision.reason}")

            # Check which tests fired
            failed_tests = [
                (r["test"], r.get("p_value", 0))
                for r in decision.test_results
                if r.get("is_degraded") or r.get("is_significant")
            ]
            print(f"     Failed tests: {len(failed_tests)}")
            for test_name, p_val in failed_tests:
                print(f"       - {test_name} (p={p_val:.4e})")

            # Simulate rollback
            model_registry._challenger = None
            redis_client.clear_rollback_flag()
            rollback_manager.acknowledge_rollback()

            total_time = (datetime.utcnow() - deployment_time).total_seconds()

            print(f"\n7. Rollback applied (total time: {total_time:.1f}s)")

            return {
                "status": "success",
                "total_time_seconds": total_time,
                "detection_latency_seconds": detection_elapsed,
                "degradation_detected": True,
                "model_type": "RandomForestRegressor",
                "champion_trees": 50,
                "challenger_trees": 5,
                "predictions_sent": 80 + 120,
                "failed_tests": [t[0] for t in failed_tests],
            }
        else:
            return {
                "status": "failed",
                "reason": "Degradation not detected despite model degradation",
                "grace_period_status": detector.get_grace_period_status(),
            }

    except Exception as e:
        log.error("test_error", error=str(e), traceback=True)
        return {"status": "failed", "error": str(e)}

    finally:
        await prediction_logger.stop()


async def main():
    """Run sklearn integration test."""
    print("\n" + "=" * 70)
    print("SKLEARN INTEGRATION TEST: Real Model Shadow Deployment")
    print("=" * 70)

    result = await run_sklearn_test()

    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)

    if result["status"] == "success":
        print("\n✓ PASS: Shadow deployment with real ML model validated\n")
        print(f"  Model Type: {result['model_type']}")
        print(f"  Champion: {result['champion_trees']} trees (full dataset)")
        print(f"  Challenger: {result['challenger_trees']} trees (degraded)")
        print(f"  Predictions: {result['predictions_sent']} total")
        print(f"  Degradation Detected: {result['degradation_detected']}")
        print(f"  Failed Tests: {', '.join(result['failed_tests'])}")
        print(f"  Detection Latency: {result['detection_latency_seconds']:.3f}s")
        print(f"  Total Time (deployment → rollback): {result['total_time_seconds']:.1f}s")
        return 0
    else:
        print("\n✗ FAIL\n")
        print(f"  Reason: {result.get('reason', result.get('error', 'Unknown'))}")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    print("=" * 70 + "\n")
    sys.exit(exit_code)
