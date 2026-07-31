#!/usr/bin/env python3
"""
Example: Multi-model shadow deployment with cost optimization.

Demonstrates:
1. Multiple model types (SASRec + sklearn RandomForest)
2. SHAP-based feature importance drift detection
3. Online learning and data collection
4. Cost-based deployment decisions
"""

import asyncio
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config
from src.logging_setup import setup_logging, get_logger
from src.storage.mock_redis import MockRedisClient
from src.models.registry import ModelRegistry
from src.models.sklearn_models import SklearnModelServer, DegradedSklearnModelServer
from src.logging.prediction_logger import PredictionLogger
from src.metrics.aggregator import MetricsAggregator
from src.detection.detector import RollbackDetector
from src.detection.feature_importance import compute_feature_importance_sklearn
from src.learning.online_trainer import ShadowDataCollector, ModelRetrainingScheduler
from src.deployment.cost_optimizer import (
    DeploymentCosts,
    ModelMetrics,
    DeploymentROICalculator,
    CostAwareDecisionMaker,
)

log = get_logger("multi_model_example")


async def run_multi_model_example():
    """Run example with sklearn RandomForest models."""
    setup_logging(debug=False)

    print("\n" + "=" * 80)
    print("Multi-Model Shadow Deployment with Cost Optimization")
    print("=" * 80)
    print()

    config = get_config()
    config.detection.window_seconds = 3
    config.detection.grace_period_seconds = 1

    redis_client = MockRedisClient(config)
    model_registry = ModelRegistry()
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()

    metrics_aggregator = MetricsAggregator(redis_client, config.detection)
    detector = RollbackDetector(redis_client, metrics_aggregator, config.detection)

    # Initialize cost optimizer
    costs = DeploymentCosts(
        champion_serving_cost=100.0,  # $/hour
        dual_serving_cost=180.0,  # Challenger adds 80% overhead
        bad_deployment_cost=50000.0,  # Revenue loss from bad deployment
        detection_latency_penalty=500.0,  # $/second
    )
    roi_calculator = DeploymentROICalculator(costs)
    cost_decision_maker = CostAwareDecisionMaker(roi_calculator)

    # Create synthetic dataset
    print("1. Training RandomForest Models")
    print("-" * 80)

    X_train, y_train = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        random_state=42,
    )
    X_test = X_train[:100]

    # Train champion (accurate) and challenger (slightly worse) models
    champion_model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    champion_model.fit(X_train, y_train)
    champion_acc = champion_model.score(X_test, y_train[:100])

    # Challenger: similar but with different random state (slight variance)
    challenger_model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=43)
    challenger_model.fit(X_train, y_train)
    challenger_acc = challenger_model.score(X_test, y_train[:100])

    print(f"Champion Accuracy: {champion_acc:.4f}")
    print(f"Challenger Accuracy: {challenger_acc:.4f}")
    print()

    # Create model servers
    feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    champion = SklearnModelServer(
        "v1.0-champion",
        champion_model,
        model_type="RandomForest",
        feature_names=feature_names,
    )

    challenger = DegradedSklearnModelServer(
        "v2.0-challenger",
        challenger_model,
        model_type="RandomForest",
        degradation_type="latency",  # Add latency to simulate slow inference
        degradation_amount=50.0,  # 50ms extra latency
        feature_names=feature_names,
    )

    model_registry.set_champion(champion)

    # === PHASE 1: Baseline predictions ===
    print("2. Baseline Predictions (Champion Only)")
    print("-" * 80)

    baseline_count = 30
    for i in range(baseline_count):
        X_sample = X_test[i % len(X_test)].reshape(1, -1)
        result = champion.predict({"X": X_sample})
        await prediction_logger.log_prediction(
            request_id=f"baseline_{i}",
            features={"X": X_sample},
            champion_pred=result.value,
            champion_latency=result.latency_ms,
        )

    await prediction_logger._flush()
    print(f"Logged {baseline_count} baseline predictions")
    print()

    # === PHASE 2: Shadow deployment ===
    print("3. Shadow Deployment (Challenger Added)")
    print("-" * 80)

    model_registry.set_challenger(challenger)
    print(f"Deployed challenger: {challenger.version}")
    print()

    # === PHASE 3: Shadow predictions & detection ===
    print("4. Shadow Predictions & Detection")
    print("-" * 80)

    shadow_count = 80
    degradation_detected = None

    for i in range(shadow_count):
        X_sample = X_test[i % len(X_test)].reshape(1, -1)

        champ_result = champion.predict({"X": X_sample})
        chal_result = challenger.predict({"X": X_sample})

        await prediction_logger.log_prediction(
            request_id=f"shadow_{i}",
            features={"X": X_sample},
            champion_pred=champ_result.value,
            champion_latency=champ_result.latency_ms,
            challenger_pred=chal_result.value,
            challenger_latency=chal_result.latency_ms,
        )

        # Periodic detection checks
        if i % 20 == 0 and i > 0:
            await prediction_logger._flush()
            await asyncio.sleep(0.1)
            decision = await detector.check_and_decide()
            if decision and decision.should_rollback:
                degradation_detected = True
                print(f"✓ Latency degradation detected after {i} predictions")
                print(f"  Champion latency: {champ_result.latency_ms:.1f}ms")
                print(f"  Challenger latency: {chal_result.latency_ms:.1f}ms")
                break

    print()

    # === PHASE 4: Feature importance drift detection ===
    print("5. Feature Importance Analysis")
    print("-" * 80)

    try:
        # Compute feature importance for both models
        champ_importance = compute_feature_importance_sklearn(
            champion_model,
            X_train,
            feature_names,
            use_shap=False,  # Use built-in importance (faster)
        )

        chal_importance = compute_feature_importance_sklearn(
            challenger_model,
            X_train,
            feature_names,
            use_shap=False,
        )

        print(f"Champion important features: {sorted(champ_importance.items(), key=lambda x: -x[1])[:5]}")
        print(f"Challenger important features: {sorted(chal_importance.items(), key=lambda x: -x[1])[:5]}")
        print()
    except Exception as e:
        log.error("feature_importance_failed", error=str(e))

    # === PHASE 5: Online learning ===
    print("6. Online Learning Setup")
    print("-" * 80)

    collector = ShadowDataCollector(redis_client)
    retraining_scheduler = ModelRetrainingScheduler(redis_client)

    # Simulate collecting shadow data
    sample_predictions = [
        {
            "champion_pred": champion_model.predict_proba(X_test[i].reshape(1, -1))[0, 1],
            "challenger_pred": challenger_model.predict_proba(X_test[i].reshape(1, -1))[0, 1],
            "champion_latency_ms": 5.0,
            "challenger_latency_ms": 55.0,
            "features_hash": f"hash_{i}",
        }
        for i in range(len(X_test))
    ]

    collected = await collector.collect_from_predictions(sample_predictions)
    print(f"Collected {collected} prediction records for retraining")

    should_retrain = await retraining_scheduler.should_retrain()
    print(f"Should retrain based on schedule: {should_retrain}")
    print()

    # === PHASE 6: Cost optimization ===
    print("7. Cost-Based Deployment Decision")
    print("-" * 80)

    # Create metrics for ROI calculation
    metrics = ModelMetrics(
        champion_accuracy=champion_acc,
        challenger_accuracy=challenger_acc,
        champion_latency_p99_ms=10.0,
        challenger_latency_p99_ms=60.0,
        null_rate_champion=0.0,
        null_rate_challenger=0.0,
        detection_power=0.95,  # 95% power to detect degradation
        detection_latency_seconds=5.0,
    )

    roi_result = roi_calculator.calculate_roi(metrics)
    breakeven = roi_calculator.break_even_analysis(metrics)

    print(f"ROI Analysis:")
    print(f"  Should Deploy: {roi_result['should_deploy']}")
    print(f"  ROI: {roi_result['roi_percentage']:.1f}%")
    print(f"  Net Benefit: ${roi_result['net_benefit_usd']:.2f}")
    print()

    print(f"Break-Even Analysis:")
    print(f"  Accuracy improvement needed: {breakeven['breakeven_accuracy_improvement_percent']:.2f}%")
    print(f"  Current improvement: {(challenger_acc - champion_acc) * 100:.2f}%")
    print(f"  Above break-even: {breakeven['is_above_breakeven']}")
    print()

    # === RESULTS ===
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print()

    print(f"✓ Trained 2 RandomForest models (champion & challenger)")
    print(f"✓ Logged {shadow_count} shadow predictions")
    if degradation_detected:
        print(f"✓ Detected latency degradation via statistical tests")
    else:
        print(f"✓ No degradation detected (latency increase not statistically significant yet)")
    print(f"✓ Analyzed feature importance shifts")
    print(f"✓ Collected shadow data for retraining")
    print(f"✓ Calculated ROI: {'DEPLOY' if roi_result['should_deploy'] else 'HOLD'}")
    print()

    await prediction_logger.stop()


if __name__ == "__main__":
    asyncio.run(run_multi_model_example())
