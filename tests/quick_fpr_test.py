"""
Quick FPR test: Run 10 deployments per degradation level (faster than 20x).
Gives rough calibration in 5 minutes instead of 20.
"""

import asyncio
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import make_regression

from src.config import get_config
from src.logging_setup import setup_logging, get_logger
from src.storage.mock_redis import MockRedisClient
from src.models.registry import ModelRegistry
from src.models.sklearn_wrapper import SklearnModelServer
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator
from src.detection.detector import RollbackDetector
from src.rollback.manager import RollbackManager, RollbackHistory

log = get_logger("quick_fpr_test")


async def test_degradation_level(
    base_model,
    X_train,
    y_train,
    trees_reduction: float,  # 0.5 = half the trees, 1.0 = same trees
    num_deployments: int = 10,
) -> dict:
    """Run deployments with specific degradation."""
    config = get_config()
    config.detection.window_seconds = 5
    config.detection.grace_period_seconds = 1

    detections = []

    for dep_num in range(num_deployments):
        redis_client = MockRedisClient(config)
        model_registry = ModelRegistry()
        prediction_logger = PredictionLogger(redis_client, config.logging)
        await prediction_logger.start()

        metrics_aggregator = MetricsAggregator(redis_client, config.detection)
        detector = RollbackDetector(redis_client, metrics_aggregator, config.detection)

        try:
            # Champion: full model
            champion = SklearnModelServer("v1", base_model, 10)
            model_registry.set_champion(champion)

            # Baseline predictions
            X_test, _ = make_regression(n_samples=80, n_features=10, random_state=dep_num)

            for i in range(80):
                features = {f"feature_{j}": float(X_test[i, j]) for j in range(10)}
                result = champion.predict(features)
                await prediction_logger.log_prediction(
                    request_id=f"base_{dep_num}_{i}",
                    features=features,
                    champion_pred=result.value,
                    champion_latency=result.latency_ms,
                )

            await prediction_logger._flush()
            await asyncio.sleep(0.5)
            await metrics_aggregator.aggregate()
            await asyncio.sleep(1.5)  # Grace period

            # Challenger: degraded (fewer trees, potentially different training data)
            degraded_model = RandomForestRegressor(
                n_estimators=int(50 * trees_reduction),
                random_state=42,
            )

            # For "no degradation" test: Use same training data as champion
            # For degradation tests: Use smaller training data to simulate poor training
            if trees_reduction == 1.0:
                # Same model, same data = true "no degradation"
                degraded_model.fit(X_train, y_train)
            else:
                # Degraded: fewer trees AND/OR less training data
                X_small, y_small = make_regression(n_samples=100, n_features=10, random_state=42)
                degraded_model.fit(X_small, y_small)

            challenger = SklearnModelServer("v2", degraded_model, 10)
            model_registry.set_challenger(challenger)

            # Shadow predictions
            X_test2, _ = make_regression(n_samples=120, n_features=10, random_state=dep_num + 100)

            for i in range(120):
                features = {f"feature_{j}": float(X_test2[i, j]) for j in range(10)}
                champ_result = champion.predict(features)
                chal_result = challenger.predict(features)

                await prediction_logger.log_prediction(
                    request_id=f"shadow_{dep_num}_{i}",
                    features=features,
                    champion_pred=champ_result.value,
                    champion_latency=champ_result.latency_ms,
                    challenger_pred=chal_result.value,
                    challenger_latency=chal_result.latency_ms,
                )

            await prediction_logger._flush()
            await asyncio.sleep(0.5)

            # Detect
            decision = await detector.check_and_decide()
            detections.append(decision is not None and decision.should_rollback)

        finally:
            await prediction_logger.stop()

    detection_rate = sum(detections) / len(detections) if detections else 0
    return {
        "degradation": f"{(1-trees_reduction)*100:.0f}%",
        "deployments": num_deployments,
        "detections": sum(detections),
        "detection_rate": detection_rate,
    }


async def main():
    """Run quick FPR calibration."""
    setup_logging(debug=False)

    print("\n" + "=" * 70)
    print("QUICK FALSE POSITIVE RATE CALIBRATION (sklearn RandomForest)")
    print("=" * 70)
    print("\n10 deployments per degradation level (~5 min total)\n")

    # Train base model
    X_train, y_train = make_regression(n_samples=200, n_features=10, random_state=42)
    base_model = RandomForestRegressor(n_estimators=50, random_state=42)
    base_model.fit(X_train, y_train)

    # Test degradation levels
    scenarios = [
        (1.0, "No degradation (same model)"),
        (0.5, "50% degradation (25 trees)"),
        (0.3, "70% degradation (15 trees)"),
        (0.1, "90% degradation (5 trees)"),
    ]

    results = []

    for trees_factor, label in scenarios:
        print(f"Testing: {label}...")
        result = await test_degradation_level(base_model, X_train, y_train, trees_factor, num_deployments=10)
        results.append((label, result))
        print(f"  Detection rate: {result['detection_rate']:.1%} ({result['detections']}/{result['deployments']})\n")

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\n{'Scenario':<40} {'Detection Rate':<20} {'Sample':<10}")
    print("-" * 70)

    for label, result in results:
        detection = result["detection_rate"]
        sample = f"{result['detections']}/{result['deployments']}"
        print(f"{label:<40} {detection:>18.1%} {sample:>10}")

    # Analysis
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    no_deg = results[0][1]["detection_rate"]
    mild_deg = results[1][1]["detection_rate"]  # 50% degradation
    severe_deg = results[3][1]["detection_rate"]  # 90% degradation

    print(f"\nFalse Positive Rate: {no_deg:.1%}")
    if no_deg <= 0.05:
        print("  ✓ PASS: <5% FP rate on stable models")
    elif no_deg <= 0.10:
        print("  ⚠️ WARN: ~10% FP rate (acceptable)")
    else:
        print("  ❌ FAIL: >10% FP rate (too many false alarms)")

    print(f"\nDetection of Mild Degradation (50% trees): {mild_deg:.1%}")
    if mild_deg >= 0.80:
        print("  ✓ PASS: Strong detection")
    elif mild_deg >= 0.50:
        print("  ⚠️ WARN: Moderate detection (~50%)")
    else:
        print("  ❌ FAIL: Weak detection")

    print(f"\nDetection of Severe Degradation (90% trees): {severe_deg:.1%}")
    if severe_deg >= 0.90:
        print("  ✓ PASS: Excellent detection")
    else:
        print("  ⚠️ WARN: Should be higher for obvious degradation")

    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    print("=" * 70 + "\n")
    sys.exit(exit_code)
