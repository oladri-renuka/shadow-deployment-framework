"""
Cost optimization for shadow deployment decisions.
Calculates ROI of deploying a new model given degradation risk and latency overhead.
"""

from typing import Dict, Any
from dataclasses import dataclass
from ..logging_setup import get_logger

log = get_logger("cost_optimizer")


@dataclass
class DeploymentCosts:
    """Per-hour costs for serving models."""
    champion_serving_cost: float  # Cost to serve champion ($/hour)
    dual_serving_cost: float  # Cost to serve champion + challenger ($/hour)
    bad_deployment_cost: float  # Cost per bad deployment (revenue loss, SLA penalties, etc.)
    detection_latency_penalty: float  # Cost per second of detection latency ($/sec)


@dataclass
class ModelMetrics:
    """Metrics about model performance."""
    champion_accuracy: float  # Accuracy or AUC (0-1)
    challenger_accuracy: float
    champion_latency_p99_ms: float  # P99 latency
    challenger_latency_p99_ms: float
    null_rate_champion: float  # Percentage of null predictions
    null_rate_challenger: float
    detection_power: float  # Statistical power (0-1)
    detection_latency_seconds: float  # Expected detection latency


class DeploymentROICalculator:
    """Calculate ROI of deploying challenger model."""

    def __init__(
        self,
        costs: DeploymentCosts,
        hours_until_deployment: float = 24,
        expected_annual_revenue: float = 1e6,
    ):
        """
        Args:
            costs: DeploymentCosts configuration
            hours_until_deployment: How long to run shadow deployment before decision
            expected_annual_revenue: Annual revenue (to calculate percentage costs)
        """
        self.costs = costs
        self.hours_until_deployment = hours_until_deployment
        self.expected_annual_revenue = expected_annual_revenue
        self.hourly_revenue = expected_annual_revenue / (365.25 * 24)

    def calculate_roi(self, metrics: ModelMetrics) -> Dict[str, Any]:
        """
        Calculate ROI of deploying challenger.

        Returns:
            - roi_percentage: ROI as percentage of deployment cost
            - should_deploy: Boolean recommendation
            - cost_summary: Breakdown of costs
            - risk_summary: Breakdown of risks
        """
        # 1. BENEFITS of deploying challenger
        # Improvement in accuracy = increased conversion or engagement
        accuracy_improvement = metrics.challenger_accuracy - metrics.champion_accuracy
        conversion_improvement = max(0.0, accuracy_improvement * self.hourly_revenue)  # Optimistic: 1% accuracy = 1% revenue

        # Reduction in latency = better UX
        latency_improvement_ms = metrics.champion_latency_p99_ms - metrics.challenger_latency_p99_ms
        latency_value = max(0.0, latency_improvement_ms * 10)  # Optimistic: each ms worth $10/hour

        # Reduction in null rate = better user experience
        null_rate_improvement = metrics.null_rate_champion - metrics.null_rate_challenger
        null_value = max(0.0, null_rate_improvement * self.hourly_revenue * 0.1)

        total_hourly_benefit = conversion_improvement + latency_value + null_value

        # 2. COSTS of shadow deployment
        # Cost of running dual models during testing
        shadow_cost_per_hour = self.costs.dual_serving_cost - self.costs.champion_serving_cost
        total_shadow_cost = shadow_cost_per_hour * self.hours_until_deployment

        # 3. RISK of bad deployment (if detection fails)
        # Expected cost = P(bad deployment) * cost_per_bad_deployment
        # P(bad deployment) = 1 - detection_power (chance detection misses degradation)
        detection_failure_rate = 1.0 - metrics.detection_power
        bad_deployment_expected_cost = detection_failure_rate * self.costs.bad_deployment_cost

        # Cost of detection latency (revenue loss during detection window)
        detection_latency_cost = metrics.detection_latency_seconds * self.costs.detection_latency_penalty

        total_risk_cost = bad_deployment_expected_cost + detection_latency_cost

        # 4. ONGOING COST of deployed challenger
        # If we deploy, we save the shadow serving cost but incur ongoing cost difference
        deployed_serving_cost = self.costs.dual_serving_cost - self.costs.champion_serving_cost

        # 5. CALCULATE NET ROI
        # Conservative: assume we deploy for 30 days before next decision
        deployment_duration_days = 30
        ongoing_cost = deployed_serving_cost * 24 * deployment_duration_days

        # ROI = (benefits - costs - risks) / total_costs
        total_costs = total_shadow_cost + total_risk_cost + ongoing_cost
        net_benefit = total_hourly_benefit * 24 * deployment_duration_days - total_costs

        roi_percentage = (net_benefit / total_costs * 100) if total_costs > 0 else 0

        # Decision threshold: deploy if ROI > 5% or accuracy improvement > 1%
        should_deploy = (
            (roi_percentage > 5.0) or
            (accuracy_improvement > 0.01 and roi_percentage > -10.0)
        )

        return {
            "should_deploy": should_deploy,
            "roi_percentage": float(roi_percentage),
            "net_benefit_usd": float(net_benefit),
            "benefits": {
                "accuracy_improvement": float(accuracy_improvement),
                "hourly_benefit_usd": float(total_hourly_benefit),
                "latency_improvement_ms": float(latency_improvement_ms),
                "null_rate_improvement": float(null_rate_improvement),
            },
            "costs": {
                "shadow_deployment_cost_usd": float(total_shadow_cost),
                "risk_cost_usd": float(total_risk_cost),
                "bad_deployment_expected_cost_usd": float(bad_deployment_expected_cost),
                "detection_latency_cost_usd": float(detection_latency_cost),
                "ongoing_deployment_cost_usd": float(ongoing_cost),
            },
            "metrics": {
                "detection_power": float(metrics.detection_power),
                "detection_failure_rate": float(detection_failure_rate),
                "detection_latency_seconds": float(metrics.detection_latency_seconds),
            },
        }

    def break_even_analysis(self, metrics: ModelMetrics) -> Dict[str, Any]:
        """
        Find the accuracy improvement needed for deployment to break even.
        """
        shadow_cost = (self.costs.dual_serving_cost - self.costs.champion_serving_cost) * self.hours_until_deployment
        risk_cost = (1.0 - metrics.detection_power) * self.costs.bad_deployment_cost

        total_cost = shadow_cost + risk_cost

        # Revenue needed to break even
        breakeven_revenue = total_cost / (30 * 24)  # Per hour for 30-day deployment

        # Convert to accuracy improvement (assuming 1% accuracy = 1% revenue)
        breakeven_accuracy_improvement = breakeven_revenue / self.hourly_revenue

        return {
            "shadow_cost_usd": float(shadow_cost),
            "risk_cost_usd": float(risk_cost),
            "total_cost_to_breakeven_usd": float(total_cost),
            "breakeven_accuracy_improvement": float(breakeven_accuracy_improvement),
            "breakeven_accuracy_improvement_percent": float(breakeven_accuracy_improvement * 100),
            "current_accuracy_improvement": float(metrics.challenger_accuracy - metrics.champion_accuracy),
            "is_above_breakeven": float(metrics.challenger_accuracy - metrics.champion_accuracy) > breakeven_accuracy_improvement,
        }


class CostAwareDecisionMaker:
    """Make deployment decisions based on cost and risk."""

    def __init__(self, calculator: DeploymentROICalculator):
        self.calculator = calculator

    def decide_deployment(
        self,
        detection_result: Dict[str, Any],
        metrics: ModelMetrics,
    ) -> Dict[str, Any]:
        """
        Make deployment decision based on detection and cost.

        detection_result: Output from RollbackDetector
        metrics: ModelMetrics for ROI calculation
        """
        # If degradation detected, reject challenger
        if detection_result and detection_result.get("should_rollback"):
            return {
                "decision": "REJECT",
                "reason": "Degradation detected",
                "confidence": "high",
            }

        # Otherwise, calculate ROI and make cost-based decision
        roi = self.calculator.calculate_roi(metrics)

        decision = "DEPLOY" if roi["should_deploy"] else "HOLD"

        return {
            "decision": decision,
            "reason": f"ROI: {roi['roi_percentage']:.1f}% ("
            f"Accuracy: {roi['benefits']['accuracy_improvement']:+.3f}, "
            f"Risk: {1 - metrics.detection_power:.1%} detection failure rate)",
            "confidence": "medium" if abs(roi["roi_percentage"]) < 10 else "high",
            "roi_analysis": roi,
        }
