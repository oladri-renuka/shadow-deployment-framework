# Advanced Features Guide

## 1. Multi-Model Support

The framework supports multiple model architectures out of the box:

### Supported Model Types
- **Neural Networks**: PyTorch models (SASRec, transformers, etc.)
- **Tree-based**: RandomForest, GradientBoosting, XGBoost
- **Linear Models**: LogisticRegression, Ridge, Lasso
- **Custom Models**: Extend `ModelServer` base class

### Using Scikit-learn Models

```python
from sklearn.ensemble import RandomForestClassifier
from src.models.sklearn_models import SklearnModelServer, DegradedSklearnModelServer

# Train model
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)

# Wrap for shadow deployment
champion = SklearnModelServer(
    version="v1.0",
    model=rf,
    model_type="RandomForest",
    feature_names=["feature_0", "feature_1", ...]
)

# Make predictions
result = champion.predict({"X": feature_vector})
print(f"Prediction: {result.value}, Latency: {result.latency_ms}ms")
```

### Using Custom Models

```python
from src.models.base import ModelServer, PredictionResult

class MyModelServer(ModelServer):
    def __init__(self, version, model):
        super().__init__(version, model_type="MyCustomModel")
        self.model = model
    
    def predict(self, features):
        # Your prediction logic
        return PredictionResult(
            value=prediction,
            latency_ms=latency,
            is_null=False
        )
    
    def _get_feature_count(self):
        return 20  # Number of features
```

## 2. Feature Importance Drift Detection

Automatically detect when models shift their reliance on different features.

### Using SHAP (Recommended)

```python
from src.detection.feature_importance import compute_feature_importance_sklearn

# Requires: pip install shap
importances = compute_feature_importance_sklearn(
    model=my_model,
    X=training_data,
    feature_names=["feature_0", "feature_1", ...],
    use_shap=True,  # Use SHAP (TreeExplainer or KernelExplainer)
    background_samples=100
)

# Output: {"feature_0": 0.45, "feature_1": 0.30, ...}
```

### Gradient-based (for Neural Networks)

```python
from src.detection.feature_importance import compute_feature_importance_sasrec

importances = compute_feature_importance_sasrec(
    model=torch_model,
    user_history=[10, 20, 30],
    candidate_ids=list(range(1, 201)),
    num_samples=10
)
```

### Built-in Feature Importances

For sklearn models without SHAP:

```python
importances = compute_feature_importance_sklearn(
    model=my_model,
    X=training_data,
    use_shap=False  # Use model.feature_importances_
)
```

### Drift Detection

```python
from src.detection.statistical_tests import feature_importance_drift

is_degraded, result = feature_importance_drift(
    champion_importances={"feat_a": 0.5, "feat_b": 0.3, "feat_c": 0.2},
    challenger_importances={"feat_a": 0.2, "feat_b": 0.4, "feat_c": 0.4},
    p_threshold=0.01,
    degradation_threshold=0.15
)

if is_degraded:
    print("Feature importance distribution shifted significantly")
    print(f"KL divergence: {result['kl_divergence']:.4f}")
    print(f"p-value: {result['p_value']:.2e}")
```

## 3. Online Learning

Collect shadow deployment data and automatically schedule retraining.

### Data Collection

```python
from src.learning.online_trainer import ShadowDataCollector

collector = ShadowDataCollector(redis_client, retention_days=7)

# Collect predictions from shadow phase
collected = await collector.collect_from_predictions(
    predictions=[
        {
            "champion_pred": 0.95,
            "challenger_pred": 0.92,
            "champion_latency_ms": 10,
            "challenger_latency_ms": 15,
            "features_hash": "abc123"
        },
        # ...more predictions
    ],
    labels=[1, 0, 1, ...]  # Optional: ground truth labels
)

print(f"Collected {collected} samples")
```

### Retraining Scheduling

```python
from src.learning.online_trainer import ModelRetrainingScheduler

scheduler = ModelRetrainingScheduler(
    redis_client,
    retraining_interval_hours=24,
    min_samples_for_retraining=1000
)

# Check if retraining should happen
if await scheduler.should_retrain():
    # Get prepared data
    data = await scheduler.prepare_retraining_data()
    print(f"Available samples: {data['total_samples']}")
    print(f"Mean performance gap: {data['mean_performance_gap']:.4f}")
    
    # Retrain your model here
    # ...
    
    # Record completion
    scheduler.record_retraining_completion(metrics)
```

### Data Analysis

```python
data = await scheduler.prepare_retraining_data()

print(data)
# {
#     "status": "ready",
#     "total_samples": 5000,
#     "champion_predictions": [...],
#     "challenger_predictions": [...],
#     "performance_gaps": [...],
#     "mean_performance_gap": 0.032,
#     "max_performance_gap": 0.156,
#     "labels_available": True
# }
```

## 4. Cost Optimization

Make data-driven deployment decisions based on cost and risk.

### ROI Calculation

```python
from src.deployment.cost_optimizer import (
    DeploymentCosts,
    ModelMetrics,
    DeploymentROICalculator
)

# Define costs (per hour)
costs = DeploymentCosts(
    champion_serving_cost=100.0,      # Cost to serve champion
    dual_serving_cost=180.0,          # Cost to serve both models
    bad_deployment_cost=50000.0,      # Revenue loss from bad deployment
    detection_latency_penalty=500.0   # Cost per second of detection latency
)

# Define model metrics
metrics = ModelMetrics(
    champion_accuracy=0.92,
    challenger_accuracy=0.94,
    champion_latency_p99_ms=50,
    challenger_latency_p99_ms=55,
    null_rate_champion=0.01,
    null_rate_challenger=0.02,
    detection_power=0.95,             # Statistical power
    detection_latency_seconds=5.0     # Expected detection latency
)

# Calculate ROI
calculator = DeploymentROICalculator(
    costs=costs,
    hours_until_deployment=24,
    expected_annual_revenue=1e6
)

roi = calculator.calculate_roi(metrics)

print(f"Should deploy: {roi['should_deploy']}")
print(f"ROI: {roi['roi_percentage']:.1f}%")
print(f"Net benefit: ${roi['net_benefit_usd']:.2f}")
print(f"\nBenefits:")
for k, v in roi['benefits'].items():
    print(f"  {k}: {v}")
print(f"\nCosts:")
for k, v in roi['costs'].items():
    print(f"  {k}: ${v:.2f}")
```

### Break-Even Analysis

```python
breakeven = calculator.break_even_analysis(metrics)

print(f"Accuracy improvement needed: {breakeven['breakeven_accuracy_improvement_percent']:.2f}%")
print(f"Current improvement: {(metrics.challenger_accuracy - metrics.champion_accuracy) * 100:.2f}%")
print(f"Above break-even: {breakeven['is_above_breakeven']}")
```

### Cost-Aware Decision Making

```python
from src.deployment.cost_optimizer import CostAwareDecisionMaker

decision_maker = CostAwareDecisionMaker(calculator)

decision = decision_maker.decide_deployment(
    detection_result=detection_output,
    metrics=metrics
)

print(f"Decision: {decision['decision']}")  # DEPLOY, HOLD, or REJECT
print(f"Reason: {decision['reason']}")
print(f"Confidence: {decision['confidence']}")  # high, medium, low
```

## 5. Complete Workflow Example

```python
import asyncio
from sklearn.ensemble import RandomForestClassifier

async def full_workflow():
    # 1. Setup
    config = get_config()
    redis_client = MockRedisClient(config)
    model_registry = ModelRegistry()
    
    # 2. Train models
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    
    # 3. Create model servers
    champion = SklearnModelServer("v1.0", rf)
    challenger = DegradedSklearnModelServer("v2.0", rf, degradation_amount=30)
    
    model_registry.set_champion(champion)
    model_registry.set_challenger(challenger)
    
    # 4. Log predictions
    prediction_logger = PredictionLogger(redis_client, config.logging)
    await prediction_logger.start()
    
    for i, X in enumerate(X_test):
        champ_result = champion.predict({"X": X})
        chal_result = challenger.predict({"X": X})
        await prediction_logger.log_prediction(
            request_id=f"req_{i}",
            features={"X": X},
            champion_pred=champ_result.value,
            champion_latency=champ_result.latency_ms,
            challenger_pred=chal_result.value,
            challenger_latency=chal_result.latency_ms,
        )
    
    # 5. Detect degradation
    detector = RollbackDetector(redis_client, ...)
    decision = await detector.check_and_decide()
    
    # 6. Collect shadow data
    collector = ShadowDataCollector(redis_client)
    collected = await collector.collect_from_predictions(predictions)
    
    # 7. Analyze feature importance
    champ_imp = compute_feature_importance_sklearn(rf, X_train)
    chal_imp = compute_feature_importance_sklearn(rf, X_train)
    
    # 8. Calculate ROI
    roi = roi_calculator.calculate_roi(metrics)
    
    # 9. Make deployment decision
    if decision and decision.should_rollback:
        print("Degradation detected: REJECT")
    elif roi['should_deploy']:
        print("No degradation, ROI positive: DEPLOY")
    else:
        print("No degradation, ROI negative: HOLD")
    
    await prediction_logger.stop()

asyncio.run(full_workflow())
```

## Configuration

### Detection Config
```yaml
detection:
  window_seconds: 180              # Aggregation window
  grace_period_seconds: 300        # Wait before first check
  p_value_threshold: 0.01          # Significance threshold
  degradation_threshold: 0.15      # Relative degradation threshold
  latency_percentiles: [50, 95, 99] # Latency percentiles to track
```

### Cost Config
```python
costs = DeploymentCosts(
    champion_serving_cost=100.0,      # $/hour
    dual_serving_cost=180.0,          # $/hour
    bad_deployment_cost=50000.0,      # $ (one-time)
    detection_latency_penalty=500.0   # $/second
)
```

### Retraining Config
```python
scheduler = ModelRetrainingScheduler(
    redis_client,
    retraining_interval_hours=24,           # Check every 24 hours
    min_samples_for_retraining=1000         # Need 1000 samples
)
```

## Performance Tuning

### Feature Importance
- **SHAP**: Slow but accurate (KernelExplainer: O(n²), TreeExplainer: O(n log n))
- **Gradient-based**: Fast for neural networks
- **Built-in**: Fastest for sklearn tree models

### Data Collection
- Adjust `retention_days` based on storage budget
- Use `background_samples` to limit SHAP computation time
- Run collector periodically (e.g., every 24 hours) rather than continuously

### Cost Calculations
- Update `expected_annual_revenue` regularly as business metrics change
- Adjust decision thresholds based on risk tolerance
- Use A/B testing to validate actual ROI calculations

## Troubleshooting

### "SHAP not installed"
```bash
pip install shap
```

### Feature importance returns empty dict
- Ensure model has `n_features_in_` attribute or pass `feature_names`
- For custom models, use gradient-based approach instead of SHAP

### Retraining scheduler never triggers
- Check that minimum samples available: `await collector.get_collected_data()`
- Ensure time interval has passed since last retraining
- Verify data is being collected: check Redis keys `shadow_data:collected:*`

### ROI calculation always negative
- Update `expected_annual_revenue` to realistic value
- Check that cost components are in correct units ($/hour or $/second)
- Ensure accuracy improvements are meaningful (not rounding errors)
