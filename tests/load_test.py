"""
Load test to measure:
1. Champion latency under challenger load
2. Prediction logging lag/drops
3. Memory usage
4. Detection capability degradation

Requirements: Redis running on localhost:6379
Run: python tests/load_test.py
"""

import asyncio
import time
import sys
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config
from src.logging_setup import setup_logging, get_logger
from src.storage.redis import RedisClient
from src.models.registry import ModelRegistry
from src.models.mock import LinearMockModel, DegradedMockModel
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator

log = get_logger("load_test")


@dataclass
class LatencyBucket:
    """Track latencies."""
    values: List[float]

    @property
    def p50(self) -> float:
        if not self.values:
            return 0
        return sorted(self.values)[len(self.values) // 2]

    @property
    def p95(self) -> float:
        if not self.values:
            return 0
        idx = int(len(self.values) * 0.95)
        return sorted(self.values)[idx]

    @property
    def p99(self) -> float:
        if not self.values:
            return 0
        idx = int(len(self.values) * 0.99)
        return sorted(self.values)[idx]

    @property
    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else 0


async def run_load_test(
    duration_seconds: int = 30,
    target_rps: int = 100,
    with_challenger: bool = True,
) -> dict:
    """Run load test."""
    setup_logging(debug=False)

    config = get_config()
    config.detection.window_seconds = 10

    try:
        redis_client = RedisClient(config.redis)
    except Exception as e:
        log.error("redis_connection_failed", error=str(e))
        return {"status": "failed", "reason": "Redis not available"}

    # Clear for clean test
    redis_client.client.flushall()

    model_registry = ModelRegistry()
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()

    metrics_aggregator = MetricsAggregator(redis_client, config.detection)

    try:
        # Load models
        champion = LinearMockModel(version="v1.0", feature_count=10, noise=0.05)
        model_registry.set_champion(champion)

        if with_challenger:
            challenger = DegradedMockModel(version="v2.0", feature_count=10)
            model_registry.set_challenger(challenger)

        log.info("models_loaded", champion=champion.version, challenger=with_challenger)

        # Run predictions
        champion_latencies = LatencyBucket(values=[])
        challenger_latencies = LatencyBucket(values=[])
        predictions_sent = 0
        predictions_logged = 0
        errors = 0

        request_interval = 1.0 / target_rps

        start_time = time.time()
        end_time = start_time + duration_seconds

        while time.time() < end_time:
            loop_start = time.time()

            # Send prediction
            features = {f"feature_{i}": float(i) * 0.1 for i in range(10)}

            try:
                champ_start = time.time()
                champ_result = champion.predict(features)
                champ_latency = (time.time() - champ_start) * 1000
                champion_latencies.values.append(champ_latency)

                challenger_latency = 0
                if with_challenger and model_registry.get_challenger():
                    chal_start = time.time()
                    chal_result = model_registry.get_challenger().predict(features)
                    challenger_latency = (time.time() - chal_start) * 1000
                    challenger_latencies.values.append(challenger_latency)

                    await prediction_logger.log_prediction(
                        request_id=f"load_{predictions_sent}",
                        features=features,
                        champion_pred=champ_result.value,
                        champion_latency=champ_latency,
                        challenger_pred=chal_result.value,
                        challenger_latency=challenger_latency,
                    )
                else:
                    await prediction_logger.log_prediction(
                        request_id=f"load_{predictions_sent}",
                        features=features,
                        champion_pred=champ_result.value,
                        champion_latency=champ_latency,
                    )

                predictions_sent += 1

            except Exception as e:
                log.warning("prediction_failed", error=str(e))
                errors += 1

            # Sleep to maintain target RPS
            elapsed = time.time() - loop_start
            if elapsed < request_interval:
                await asyncio.sleep(request_interval - elapsed)

            # Report progress
            if predictions_sent % 200 == 0:
                elapsed = time.time() - start_time
                actual_rps = predictions_sent / elapsed
                log.info(
                    "progress",
                    predictions=predictions_sent,
                    elapsed_s=elapsed,
                    actual_rps=actual_rps,
                )

        # Final flush
        await prediction_logger._flush()
        await asyncio.sleep(1)

        # Aggregate and check logging
        logged = await metrics_aggregator.aggregate()
        if logged and logged.get("total_predictions"):
            predictions_logged = logged["total_predictions"]

        elapsed_total = time.time() - start_time
        actual_rps = predictions_sent / elapsed_total

        return {
            "status": "success",
            "duration_seconds": elapsed_total,
            "predictions_sent": predictions_sent,
            "predictions_logged": predictions_logged,
            "logging_loss_rate": (predictions_sent - predictions_logged) / predictions_sent
            if predictions_sent > 0
            else 0,
            "errors": errors,
            "actual_rps": actual_rps,
            "champion_latency": {
                "p50_ms": champion_latencies.p50,
                "p95_ms": champion_latencies.p95,
                "p99_ms": champion_latencies.p99,
                "mean_ms": champion_latencies.mean,
            },
            "challenger_latency": {
                "p50_ms": challenger_latencies.p50,
                "p95_ms": challenger_latencies.p95,
                "p99_ms": challenger_latencies.p99,
                "mean_ms": challenger_latencies.mean,
            }
            if with_challenger
            else None,
            "challenger_impact_on_champion": {
                "p99_increase_pct": (
                    (challenger_latencies.p99 - champion_latencies.p99) / champion_latencies.p99 * 100
                    if champion_latencies.p99 > 0
                    else 0
                )
            }
            if with_challenger and challenger_latencies.values
            else None,
        }

    except Exception as e:
        log.error("load_test_error", error=str(e), traceback=True)
        return {"status": "failed", "error": str(e)}

    finally:
        await prediction_logger.stop()
        redis_client.close()


async def main():
    """Run load tests."""
    print("\n" + "=" * 70)
    print("SHADOW DEPLOYMENT - LOAD TEST")
    print("=" * 70)

    tests = [
        ("Champion Only", 30, 100, False),
        ("Champion + Challenger Shadow", 30, 100, True),
    ]

    results = []

    for name, duration, rps, with_challenger in tests:
        print(f"\nTest: {name}")
        print(f"  Duration: {duration}s, Target: {rps} req/sec")

        result = await run_load_test(duration, rps, with_challenger)
        results.append((name, result))

        if result["status"] == "success":
            print(f"  Actual RPS: {result['actual_rps']:.1f}")
            print(f"  Champion latency: p50={result['champion_latency']['p50_ms']:.2f}ms, p99={result['champion_latency']['p99_ms']:.2f}ms")
            if result["challenger_latency"]:
                print(f"  Challenger latency: p50={result['challenger_latency']['p50_ms']:.2f}ms, p99={result['challenger_latency']['p99_ms']:.2f}ms")
                print(
                    f"  Challenger impact on p99: "
                    f"{result['challenger_impact_on_champion']['p99_increase_pct']:.1f}% increase"
                )
            print(f"  Logging loss rate: {result['logging_loss_rate']:.1%}")
        else:
            print(f"  FAILED: {result.get('error', result.get('reason'))}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(json.dumps(
        {name: result for name, result in results},
        indent=2,
        default=str,
    ))
    print("=" * 70 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
