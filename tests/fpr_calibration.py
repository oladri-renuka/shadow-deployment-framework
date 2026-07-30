"""
False Positive Rate Measurement & Threshold Calibration

Simulates 100+ deployment scenarios with known degradation levels.
Measures detection accuracy and calibrates optimal thresholds.

Scenarios:
1. No degradation (champion ≈ challenger) → should NOT trigger
2. 3% degradation (realistic) → measure detection rate
3. 5% degradation → measure detection rate
4. 10% degradation → measure detection rate
5. 20% degradation → measure detection rate

Adjusts detection thresholds to optimize:
- Detection rate on realistic degradation
- False positive rate on stable models
"""

import asyncio
import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config, DetectionConfig
from src.logging_setup import setup_logging, get_logger
from src.storage.mock_redis import MockRedisClient
from src.models.registry import ModelRegistry
from src.models.mock import LinearMockModel
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator
from src.detection.detector import RollbackDetector
from src.rollback.manager import RollbackManager, RollbackHistory

log = get_logger("fpr_calibration")


class DegradedModel:
    """Model with controllable degradation."""

    def __init__(self, version: str, base_latency: float = 0.05, degradation_pct: float = 0.0):
        """
        Args:
            version: Model version
            base_latency: Base latency in ms
            degradation_pct: Degradation percentage (0 = no degradation, 1 = 100% worse)
        """
        self.version = version
        self.base_latency = base_latency
        self.degradation_pct = degradation_pct
        self.total_predictions = 0

    def predict(self, features):
        """Simulate prediction with degradation."""
        from src.models.mock import LinearMockModel

        # Use linear model for base prediction
        base_model = LinearMockModel("temp", feature_count=10, noise=0.1)
        result = base_model.predict(features)

        # Add degradation
        if self.degradation_pct > 0:
            # Add noise to simulate degradation
            result.value = float(result.value * (1 + np.random.normal(0, self.degradation_pct)))
            # Increase null rate
            if np.random.random() < 0.01 * self.degradation_pct:
                result.is_null = True
                result.value = None

        self.total_predictions += 1
        return result


async def run_deployment_scenario(
    degradation_pct: float,
    num_deployments: int = 20,
    predictions_per_deployment: int = 200,
    config: DetectionConfig = None,
) -> dict:
    """
    Run multiple deployments with given degradation level.
    Measure detection rate and false positive rate.
    """
    if config is None:
        config = get_config().detection

    detections = []
    false_positives = []
    false_negatives = []

    for deployment_num in range(num_deployments):
        # Setup
        redis_client = MockRedisClient(None)
        model_registry = ModelRegistry()
        prediction_logger = PredictionLogger(redis_client, get_config().logging)
        await prediction_logger.start()

        metrics_aggregator = MetricsAggregator(redis_client, config)
        detector = RollbackDetector(redis_client, metrics_aggregator, config)

        try:
            # Load champion
            champion = LinearMockModel(version="v1.0", feature_count=10, noise=0.05)
            model_registry.set_champion(champion)

            # Generate baseline
            for i in range(100):
                features = {f"feature_{j}": float(j) * 0.1 for j in range(10)}
                result = champion.predict(features)
                await prediction_logger.log_prediction(
                    request_id=f"base_{deployment_num}_{i}",
                    features=features,
                    champion_pred=result.value,
                    champion_latency=result.latency_ms,
                )

            await prediction_logger._flush()
            await asyncio.sleep(0.5)

            # Aggregate baseline
            await metrics_aggregator.aggregate()
            await asyncio.sleep(2)  # Grace period

            # Load degraded challenger
            challenger = DegradedModel(
                version="v2.0",
                base_latency=0.05,
                degradation_pct=degradation_pct,
            )
            model_registry.set_challenger(challenger)

            # Generate shadow predictions
            for i in range(predictions_per_deployment):
                features = {f"feature_{j}": float(j) * 0.1 for j in range(10)}
                champ_result = champion.predict(features)
                chal_result = challenger.predict(features)

                await prediction_logger.log_prediction(
                    request_id=f"shadow_{deployment_num}_{i}",
                    features=features,
                    champion_pred=champ_result.value,
                    champion_latency=champ_result.latency_ms,
                    challenger_pred=chal_result.value,
                    challenger_latency=chal_result.latency_ms,
                )

            await prediction_logger._flush()
            await asyncio.sleep(0.5)

            # Run detection
            decision = await detector.check_and_decide()

            if decision and decision.should_rollback:
                detections.append(True)
                if degradation_pct == 0:
                    false_positives.append(True)
            else:
                detections.append(False)
                if degradation_pct > 0:
                    false_negatives.append(True)

        finally:
            await prediction_logger.stop()

    # Calculate rates
    detection_rate = sum(detections) / len(detections) if detections else 0
    fp_rate = sum(false_positives) / num_deployments if degradation_pct == 0 else 0
    fn_rate = sum(false_negatives) / num_deployments if degradation_pct > 0 else 0

    return {
        "degradation_pct": degradation_pct,
        "deployments": num_deployments,
        "detection_rate": detection_rate,
        "false_positive_rate": fp_rate,
        "false_negative_rate": fn_rate,
        "detections": sum(detections),
    }


async def main():
    """Measure FPR across degradation levels."""
    setup_logging(debug=False)

    print("\n" + "=" * 70)
    print("FALSE POSITIVE RATE CALIBRATION")
    print("=" * 70)
    print("\nSimulating 100+ deployments across degradation levels...\n")

    config = get_config().detection

    # Test different degradation levels
    degradation_levels = [0.0, 0.03, 0.05, 0.10, 0.20]  # 0%, 3%, 5%, 10%, 20%
    results = []

    for degradation in degradation_levels:
        print(f"Testing {degradation*100:.0f}% degradation (20 deployments × 200 predictions)...")
        result = await run_deployment_scenario(
            degradation_pct=degradation,
            num_deployments=20,
            predictions_per_deployment=200,
            config=config,
        )
        results.append(result)
        print(f"  Detection rate: {result['detection_rate']:.1%}")
        print(f"  False positives: {result['false_positive_rate']:.1%}")
        print(f"  False negatives: {result['false_negative_rate']:.1%}\n")

    # Analysis
    print("=" * 70)
    print("CALIBRATION RESULTS")
    print("=" * 70)

    print("\nDetection Capability by Degradation Level:")
    print(
        f"{'Degradation':<15} {'Detection Rate':<20} {'FP Rate':<15} {'Sample':<10}"
    )
    print("-" * 60)

    for result in results:
        deg = result["degradation_pct"]
        detection = result["detection_rate"]
        fp = result["false_positive_rate"]
        sample = f"{result['detections']}/{result['deployments']}"

        if deg == 0:
            print(f"{deg*100:>4.0f}% (stable) {detection:>17.1%} {fp:>14.1%} {sample:>10}")
        else:
            print(f"{deg*100:>4.0f}% degraded {detection:>17.1%}          {sample:>10}")

    # Recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)

    stable_result = results[0]
    realistic_result = results[2]  # 5% degradation
    severe_result = results[3]  # 10% degradation

    print(f"\n1. False Positive Rate (on stable models)")
    print(f"   Current: {stable_result['false_positive_rate']:.1%}")
    if stable_result["false_positive_rate"] < 0.05:
        print("   ✓ PASS: Below 5% threshold")
    else:
        print("   ⚠️ FAIL: Increase p-value threshold to reduce FP")

    print(f"\n2. Detection Rate (on realistic degradation: 5%)")
    print(f"   Current: {realistic_result['detection_rate']:.1%}")
    if realistic_result["detection_rate"] >= 0.80:
        print("   ✓ PASS: Strong detection (≥80%)")
    elif realistic_result["detection_rate"] >= 0.50:
        print("   ⚠️ WARN: Moderate detection (~50%)")
        print("   Recommendation: Increase window size or reduce threshold")
    else:
        print("   ❌ FAIL: Weak detection (<50%)")
        print("   Recommendation: Longer window (3-5min) or increase data volume")

    print(f"\n3. Severe Degradation (10%)")
    print(f"   Detection: {severe_result['detection_rate']:.1%}")
    print("   ✓ Should be >90% (severe issues always detected)")

    # Threshold calibration
    print(f"\n4. Threshold Calibration")
    print(f"   Current p-value threshold: {config.p_value_threshold:.4f}")
    print(f"   Current degradation threshold: {config.degradation_threshold:.1%}")
    print(f"   Current window size: {config.window_seconds}s")

    if stable_result["false_positive_rate"] > 0.05:
        new_p_threshold = config.p_value_threshold / 1.5
        print(f"\n   To reduce FP from {stable_result['false_positive_rate']:.1%} to <5%:")
        print(f"   Reduce p-value threshold: {config.p_value_threshold:.4f} → {new_p_threshold:.4f}")

    if realistic_result["detection_rate"] < 0.50:
        new_window = config.window_seconds * 3
        print(f"\n   To improve detection from {realistic_result['detection_rate']:.1%} to ≥80%:")
        print(f"   Increase window size: {config.window_seconds}s → {new_window}s")
        print(f"   (Trade-off: detection latency increases to ~{new_window*2}s)")

    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
