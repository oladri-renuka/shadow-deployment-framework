# Shadow Deployment Framework - Architecture

## System Overview

A production ML serving system that runs two model versions simultaneously: champion (current) and challenger (new). The challenger's predictions are logged but never served. A monitoring layer compares metrics and triggers automatic rollback if statistical significance tests detect degradation.

## Core Components

### 1. Model Server (FastAPI)
- **Dual Model Loading**: Champion and challenger models loaded into memory
- **Request Handler**: Process single request through both models
- **Response Strategy**: Serve champion output to user, log challenger in background
- **Model Metadata**: Track version, timestamp, features used

### 2. Prediction Logger (Redis + Async Queue)
- **Async Write**: Non-blocking logging to Redis (don't block user requests)
- **Schema**: `{request_id, timestamp, champion_pred, challenger_pred, latency_champion, latency_challenger, features}`
- **TTL**: Auto-expire old predictions after 24h
- **Throughput**: Handle 100s of predictions/sec

### 3. Metrics Aggregator (Background Worker)
- **Window**: Aggregate metrics every 60 seconds (configurable)
- **Metrics Collected**:
  - Latency: p50, p95, p99 (champion vs challenger)
  - Prediction Distribution: mean, std, histogram (detect shift)
  - Null Rate: % of null/nan predictions
  - Feature Importance Drift: KL divergence on feature distributions
- **Storage**: Time-series DB (simple: JSON in Redis with ZSET for time ordering)

### 4. Statistical Detector (Scipy-based)
- **Tests**:
  - **Latency**: Welch's t-test (unequal variance)
  - **Distribution Shift**: Kolmogorov-Smirnov test (predictions)
  - **Null Rate**: Chi-square test (proportion increase)
  - **Threshold**: p-value < 0.05, effect size > 5% degradation
- **Decision**: FAIL if ANY metric fails
- **Grace Period**: 300 seconds (5 min) before first rollback check

### 5. Rollback Manager
- **Trigger**: Statistical detector signals degradation
- **Action**: 
  1. Write rollback decision to Redis
  2. Model server polls, detects rollback flag
  3. Stop loading challenger, revert to champion-only
  4. Log rollback event with metrics snapshot
- **Recovery Time**: < 1 minute (server polls every 5-10 seconds)
- **Persistence**: Store rollback history in SQLite for analysis

### 6. Monitoring Dashboard (FastAPI JSON endpoints)
- `/metrics` — current champion vs challenger stats
- `/status` — model versions, deployment state
- `/history` — rollback events and timeline
- `/compare` — detailed metric comparison

## Data Flow

```
User Request
    ↓
[FastAPI Server]
    ├→ Champion Model (serve)
    ├→ Challenger Model (shadow)
    └→ Response + Champion Pred to User
         ↓
    [Redis Queue] (non-blocking async)
         ↓
    [Aggregator] (every 60s)
         ├→ Fetch predictions from Redis
         ├→ Compute metrics
         ├→ Store in time-series
         └→ Publish to detector
              ↓
         [Statistical Detector]
              ├→ Compare distributions
              ├→ Run significance tests
              └→ Decision: PASS or FAIL
                   ↓
              [If FAIL]
                   └→ Rollback Manager
                        └→ Set rollback flag in Redis
                             ↓
                        [Server polls, detects flag]
                             ↓
                        [Stop challenger, serve champion only]
```

## Deployment States

1. **Initial**: Champion only, waiting for challenger
2. **Shadow**: Champion + Challenger, logging predictions
3. **Rollback**: Detected degradation, reverting to champion
4. **Healthy**: Challenger passes, ready to promote (manual step)

## Configuration

```yaml
detection:
  window_seconds: 60          # How long to aggregate metrics
  grace_period_seconds: 300   # Min time before first check
  p_value_threshold: 0.05     # Statistical significance
  degradation_threshold: 0.05 # 5% relative degradation
  
latency:
  p_values: [50, 95, 99]      # Percentiles to track
  
null_rate:
  alert_if_above: 0.01        # 1% null predictions
  
storage:
  redis_url: "redis://localhost:6379"
  retention_hours: 24
  batch_size: 1000            # Aggregate in batches
```

## Key Design Decisions

1. **Async Logging**: User never waits for logging. Challenger latency doesn't impact user experience.
2. **Statistical Testing**: Avoid "false positive" rollbacks from random noise via p-value testing.
3. **Grace Period**: Give challenger time to stabilize (5 min min) before evaluating.
4. **Fast Rollback**: < 1 min from detection to serving champion only.
5. **Immutable Predictions**: Never modify logged data, only aggregate summaries.

## Testing Strategy

- **Unit**: Model loading, metric calculation, statistical tests
- **Integration**: Full flow with mock models, verify prediction logging
- **Smoke**: Deploy degraded model as challenger, confirm rollback triggers
- **Load**: 1000 req/sec, verify no user-facing latency impact

## Open Questions / Future

- Multi-region shadow deployment (edge models)
- A/B test integration (split traffic instead of shadow)
- Feature importance from model gradients (more sophisticated drift detection)
- Dashboard UI (currently JSON endpoints only)
