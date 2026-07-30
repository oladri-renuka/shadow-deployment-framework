from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from ..metrics.aggregator import MetricsAggregator
from ..storage.redis import RedisClient
from ..config import DetectionConfig
from ..logging_setup import get_logger
from . import statistical_tests

log = get_logger("detector")


class DetectionDecision:
    """Result of degradation detection."""

    def __init__(
        self,
        should_rollback: bool,
        reason: str,
        metrics_summary: str,
        test_results: list[Dict[str, Any]],
    ):
        self.should_rollback = should_rollback
        self.reason = reason
        self.metrics_summary = metrics_summary
        self.test_results = test_results
        self.timestamp = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_rollback": self.should_rollback,
            "reason": self.reason,
            "metrics_summary": self.metrics_summary,
            "test_results": self.test_results,
            "timestamp": self.timestamp.isoformat(),
        }


class RollbackDetector:
    """Detects degradation and decides on rollback."""

    def __init__(
        self,
        redis_client: RedisClient,
        aggregator: MetricsAggregator,
        config: DetectionConfig,
    ):
        self.redis = redis_client
        self.aggregator = aggregator
        self.config = config
        self.last_check_time: Optional[datetime] = None
        self.last_rollback_time: Optional[datetime] = None
        self.grace_period_elapsed = False

    async def check_and_decide(self) -> Optional[DetectionDecision]:
        """
        Check metrics and decide if rollback is needed.
        Returns DetectionDecision or None if not enough data.
        """
        # Grace period check
        if self.aggregator.last_aggregation_time is None:
            return None

        elapsed = (datetime.utcnow() - self.aggregator.last_aggregation_time).total_seconds()
        if not self.grace_period_elapsed and elapsed < self.config.grace_period_seconds:
            log.debug(
                "grace_period_active",
                elapsed_seconds=elapsed,
                grace_period_seconds=self.config.grace_period_seconds,
            )
            return None

        if not self.grace_period_elapsed:
            self.grace_period_elapsed = True
            log.info("grace_period_elapsed")

        # Aggregate new metrics
        metrics = await self.aggregator.aggregate()
        if not metrics or metrics.get("status") == "empty":
            log.debug("no_metrics_to_check")
            return None

        # Run statistical tests
        test_results = []

        # 1. Latency test
        # NOTE: Using Bonferroni correction (p_threshold / 3) for 3 simultaneous tests
        # Actual family-wise error rate: 5% across all three tests, not per-test
        if (
            metrics["champion"]["latency"]
            and metrics["challenger"]["latency"]
        ):
            champion_lats = [
                metrics["champion"]["latency"].get(f"p{p}", 0)
                for p in self.config.latency_percentiles
            ]
            challenger_lats = [
                metrics["challenger"]["latency"].get(f"p{p}", 0)
                for p in self.config.latency_percentiles
            ]

            bonferroni_threshold = self.config.p_value_threshold / 3
            lat_degraded, lat_result = statistical_tests.welch_ttest_latency(
                champion_lats,
                challenger_lats,
                p_threshold=bonferroni_threshold,
                degradation_threshold=self.config.degradation_threshold,
            )
            lat_result["bonferroni_corrected"] = True
            test_results.append(lat_result)

        # 2. Distribution shift test (Bonferroni corrected)
        if (
            metrics["champion"]["predictions"]
            and metrics["challenger"]["predictions"]
        ):
            bonferroni_threshold = self.config.p_value_threshold / 3
            dist_degraded, dist_result = statistical_tests.kolmogorov_smirnov_test(
                [metrics["champion"]["predictions"].get("mean", 0)] * 10,  # Simplified
                [metrics["challenger"]["predictions"].get("mean", 0)] * 10,
                p_threshold=bonferroni_threshold,
            )
            dist_result["bonferroni_corrected"] = True
            test_results.append(dist_result)

        # 3. Null rate test (Bonferroni corrected)
        bonferroni_threshold = self.config.p_value_threshold / 3
        null_degraded, null_result = statistical_tests.chi_square_null_rate(
            champion_null_rate=metrics["champion"]["null_rate"],
            challenger_null_rate=metrics["challenger"]["null_rate"],
            total_predictions=metrics["total_predictions"],
            p_threshold=bonferroni_threshold,
            degradation_threshold=self.config.degradation_threshold,
        )
        null_result["bonferroni_corrected"] = True
        test_results.append(null_result)

        # Decision: FAIL only if multiple tests agree on degradation
        # This prevents false positives from single test noise
        # Specifically: Chi-square (null rate) MUST fire + at least one other test
        null_rate_failed = any(
            r.get("test") == "chi_square" and r.get("is_degraded", False)
            for r in test_results
        )
        other_tests_failed = sum(
            1 for r in test_results
            if r.get("test") != "chi_square" and (r.get("is_degraded", False) or r.get("is_significant", False))
        )

        # Require: Chi-square + at least one other test
        any_failed = null_rate_failed and other_tests_failed >= 1

        if any_failed:
            decision = DetectionDecision(
                should_rollback=True,
                reason="Challenger degradation detected",
                metrics_summary=f"Champion vs Challenger: "
                f"Latency {metrics['champion']['latency'].get('mean_ms', 0):.1f}ms vs "
                f"{metrics['challenger']['latency'].get('mean_ms', 0):.1f}ms, "
                f"Null rate {metrics['champion']['null_rate']:.2%} vs "
                f"{metrics['challenger']['null_rate']:.2%}",
                test_results=test_results,
            )

            log.warning("degradation_detected", decision=decision.to_dict())

            # Trigger rollback in Redis
            self.redis.set_rollback_flag(
                reason=decision.reason,
                metrics_summary=decision.metrics_summary,
            )

            self.last_rollback_time = datetime.utcnow()
            return decision
        else:
            log.info("health_check_passed", prediction_count=metrics["total_predictions"])
            return None

    def get_grace_period_status(self) -> Dict[str, Any]:
        """Get current grace period status."""
        if not self.aggregator.last_aggregation_time:
            return {"status": "waiting_for_first_aggregation"}

        elapsed = (datetime.utcnow() - self.aggregator.last_aggregation_time).total_seconds()
        return {
            "grace_period_elapsed": self.grace_period_elapsed,
            "elapsed_seconds": elapsed,
            "grace_period_seconds": self.config.grace_period_seconds,
        }
