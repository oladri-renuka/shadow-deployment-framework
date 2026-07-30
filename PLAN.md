# Implementation Plan - Shadow Deployment Framework

## Phase 1: Core Infrastructure (Day 1-2)

### 1.1 Project Setup
- [ ] Create directory structure
- [ ] Initialize Poetry/pip with deps: fastapi, redis, pytorch, scipy, docker
- [ ] Create docker-compose for Redis + test environment
- [ ] Set up logging and config system

**Files**: `pyproject.toml`, `docker-compose.yml`, `config.py`, `logging.py`

### 1.2 Model Loading & Server Skeleton
- [ ] Abstract base: `ModelServer` (load, predict, get_metadata)
- [ ] Implement mock models (linear regression for speed)
- [ ] FastAPI app skeleton with `/predict` endpoint
- [ ] Model versioning system (champion_v1, challenger_v1)

**Files**: `models/base.py`, `models/mock.py`, `server.py`, `models/registry.py`

### 1.3 Redis Client & Async Logging
- [ ] Redis connection pool with retry logic
- [ ] Non-blocking async prediction logger to Redis
- [ ] Batch write optimization (queue N predictions, write every 100ms)
- [ ] Schema definition for prediction objects

**Files**: `storage/redis.py`, `logging/prediction_logger.py`

---

## Phase 2: Metrics & Detection (Day 3-4)

### 2.1 Metrics Aggregator
- [ ] Fetch predictions from Redis in time windows
- [ ] Calculate latency percentiles (p50, p95, p99)
- [ ] Compute prediction distribution stats (mean, std, histogram)
- [ ] Calculate null prediction rate
- [ ] Store aggregated metrics in Redis ZSET with timestamps

**Files**: `metrics/aggregator.py`, `metrics/storage.py`

### 2.2 Statistical Detector
- [ ] Implement Welch's t-test (latency comparison)
- [ ] Implement Kolmogorov-Smirnov test (distribution shift)
- [ ] Implement Chi-square test (null rate increase)
- [ ] Decision engine: FAIL if ANY metric exceeds threshold
- [ ] Grace period enforcement (don't check first 5 min)
- [ ] Log decision with p-values and effect sizes

**Files**: `detection/statistical_tests.py`, `detection/detector.py`, `detection/decision_log.py`

### 2.3 Rollback Manager
- [ ] Write rollback flag to Redis (atomic)
- [ ] Persist rollback events to SQLite (timestamp, metrics, reason)
- [ ] Implement rollback recovery (clear flag after rollback)
- [ ] Query API for rollback history

**Files**: `rollback/manager.py`, `rollback/history_db.py`

---

## Phase 3: Integration & Deployment (Day 5-6)

### 3.1 Background Workers
- [ ] Implement aggregator as background coroutine
- [ ] Implement detector as background coroutine
- [ ] Graceful shutdown (flush pending predictions)
- [ ] Metrics polling from server (detect rollback flags)

**Files**: `workers/aggregator_worker.py`, `workers/detector_worker.py`

### 3.2 API Endpoints
- [ ] `GET /predict` — serve champion, shadow challenger
- [ ] `GET /metrics` — current champion vs challenger comparison
- [ ] `GET /status` — deployment state (versions, timestamp)
- [ ] `GET /history?limit=100` — rollback events
- [ ] `POST /models/load` — hot-load new challenger
- [ ] `POST /models/promote` — promote challenger to champion

**Files**: `api/endpoints.py`

### 3.3 Docker & Orchestration
- [ ] Dockerfile for Python service
- [ ] docker-compose.yml with Redis, app, monitoring
- [ ] Health check endpoints
- [ ] Graceful shutdown signals

**Files**: `Dockerfile`, `docker-compose.yml`

---

## Phase 4: Testing & Validation (Day 7)

### 4.1 Unit Tests
- [ ] Test metric calculations (known inputs/outputs)
- [ ] Test statistical tests (known distributions)
- [ ] Test rollback decision logic
- [ ] Test Redis logging (mock Redis)

**Files**: `tests/test_metrics.py`, `tests/test_detection.py`, `tests/test_rollback.py`

### 4.2 Integration Tests
- [ ] Full flow: prediction → logging → aggregation → detection
- [ ] Verify rollback flag triggers server state change
- [ ] Load test: 500 req/sec, verify no lag

**Files**: `tests/test_integration.py`, `tests/test_load.py`

### 4.3 Smoke Test (The Finding)
- [ ] Deploy SASRec model as champion (pretrained)
- [ ] Deploy degraded SASRec model as challenger (add noise to outputs)
- [ ] Run 1000 predictions
- [ ] Verify: degradation detected, rollback triggered within 60s
- [ ] Report: detection latency, false positive rate (0?), rollback time

**Files**: `tests/smoke_test.py`, `RESULTS.md`

---

## Phase 5: Documentation (Day 7)

### 5.1 User-Facing Docs
- [ ] README with quick start
- [ ] Configuration guide
- [ ] API reference
- [ ] Deployment guide (Docker, Kubernetes notes)

**Files**: `README.md`, `docs/CONFIG.md`, `docs/API.md`, `docs/DEPLOY.md`

### 5.2 Internal Docs
- [ ] Architecture deep-dive (already done)
- [ ] Design decisions and tradeoffs
- [ ] Troubleshooting guide

**Files**: Already have `ARCHITECTURE.md`

---

## File Structure

```
shadow-deploy/
├── README.md
├── ARCHITECTURE.md
├── PLAN.md
├── pyproject.toml
├── docker-compose.yml
├── Dockerfile
│
├── src/
│   ├── config.py                # Config loading
│   ├── logging.py               # Logging setup
│   ├── server.py                # FastAPI app + predict endpoint
│   │
│   ├── models/
│   │   ├── base.py              # ModelServer ABC
│   │   ├── mock.py              # Mock models for testing
│   │   └── registry.py          # Model versioning
│   │
│   ├── storage/
│   │   └── redis.py             # Redis connection + helpers
│   │
│   ├── logging/
│   │   └── prediction_logger.py # Async prediction logging
│   │
│   ├── metrics/
│   │   ├── aggregator.py        # Metric aggregation
│   │   └── storage.py           # Metric storage/retrieval
│   │
│   ├── detection/
│   │   ├── statistical_tests.py # Welch's t, KS, Chi-square
│   │   ├── detector.py          # Decision engine
│   │   └── decision_log.py      # Persist decisions
│   │
│   ├── rollback/
│   │   ├── manager.py           # Rollback triggering
│   │   └── history_db.py        # SQLite rollback history
│   │
│   ├── api/
│   │   └── endpoints.py         # FastAPI routes
│   │
│   └── workers/
│       ├── aggregator_worker.py # Background aggregation
│       └── detector_worker.py   # Background detection
│
├── tests/
│   ├── test_metrics.py
│   ├── test_detection.py
│   ├── test_rollback.py
│   ├── test_integration.py
│   ├── test_load.py
│   └── smoke_test.py            # The Finding
│
└── docs/
    ├── CONFIG.md
    ├── API.md
    └── DEPLOY.md
```

---

## Success Criteria

**Detection**: Identify degradation in < 120 seconds (1 aggregation window + 1 detector run)
**Rollback**: Switch to champion-only within 60 seconds of detection
**False Positives**: Zero false positive rollbacks on stable models (stat significance)
**Latency Impact**: Challenger latency doesn't affect user response time (async logging)
**Throughput**: Handle 100+ predictions/sec without queue buildup

---

## Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| Redis crashes mid-prediction | Async queue with retry; user never waits |
| Statistical test type I error | p-value threshold + effect size check |
| Rollback thrashing (flip-flop) | Cooldown period after rollback |
| Model loading failure | Graceful degradation (stay on champion) |
| Unbounded Redis memory | TTL on predictions (24h auto-expire) |
