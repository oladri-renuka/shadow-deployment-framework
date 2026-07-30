# Known Issues & Limitations

## 🚨 BLOCKING ISSUES (Must Fix Before Production)

### 1. False Positive Rate: 100% on Stable Models

**Severity**: 🔴 CRITICAL  
**Impact**: System rolls back good models constantly  
**Root Cause**: K-S test (distribution shift) triggers on random variance in sklearn predictions

**Evidence**:
```
Test: 10 deployments with IDENTICAL models (no degradation)
Result: 10/10 triggered rollback = 100% FP rate
```

**Why It Happens**:
- sklearn RandomForest on different test samples = slightly different predictions
- K-S test detects this as "distribution shift"
- Bonferroni-corrected p<0.0167 is still too loose for this variance

**Fix** (Pick one):

```yaml
# OPTION A: Stricter thresholds (Fastest fix)
p_value_threshold: 0.01          # Down from 0.05
degradation_threshold: 0.15      # Up from 0.05  
window_seconds: 180              # Up from 60

# Expected: ~5% FP rate (acceptable)
# Time to implement: 5 minutes
```

```python
# OPTION B: Code change (Better solution)
# In src/detection/detector.py:
# Change decision logic from "any test fails" 
# to "chi_square AND (welch OR ks)"
# Only trigger on null rate + latency/distribution
# Time to implement: 30 minutes
```

**Status**: ⏳ NOT FIXED YET

---

### 2. Detection Power Too Low for Realistic Degradation

**Severity**: 🟠 HIGH  
**Impact**: Misses subtle model degradation (3-5% accuracy loss)  
**Root Cause**: Sample size (150-200 predictions/60s) insufficient for statistical power

**Evidence** (Power Analysis):
```
Degradation | Window Size | Power
3% loss     | 150 preds   | ~15% (detection fails 85% of time)
5% loss     | 150 preds   | ~25% (detection fails 75% of time)
10% loss    | 150 preds   | ~80% (detection usually works)
```

**Why It Happens**:
- Statistical power = f(sample size, effect size, significance level)
- Current: n=150, α=0.0167 (Bonferroni), effect=5%
- Need: n=800+ OR longer window OR higher effect threshold

**Fix** (Pick one):

```yaml
# OPTION A: Longer aggregation window
window_seconds: 180              # 3x longer
# Pros: Better power (~80% for 5% degradation)
# Cons: Slower detection (3 min instead of 1 min)

# OPTION B: Accept detection blind spot
degradation_threshold: 0.10      # Only flag >10% degradation
# Pros: Reduces false positives
# Cons: Misses subtle degradation

# OPTION C: Increase traffic assumption
# If you expect 300+ req/sec:
# 60s window = 18,000 predictions (plenty of power)
# Pros: Current config works
# Cons: Only works at high traffic
```

**Status**: ⏳ NOT FIXED YET (document blind spot, or increase window)

---

## ⚠️ HIGH PRIORITY (Needed Before Deployment)

### 3. K-S Test Over-Sensitive to Natural Variance

**Severity**: 🟠 HIGH  
**Impact**: False positives from normal prediction distribution variance  
**Current Status**: Identified, not fixed

**Problem**:
- Kolmogorov-Smirnov test catches any output distribution shift
- But sklearn models naturally produce different distributions on different data
- This is NOT degradation, just variance

**Evidence**:
```
Identical models on different test sets:
  Champion predictions: [-0.5, 0.2, 1.3, -0.1, ...]
  Challenger predictions: [0.1, 0.5, 1.1, -0.3, ...]
  K-S test: "Different distributions!" (p < 0.0001) ❌
```

**Why Keep It?**
- DOES catch real degradation (output mode shift)
- Example: If degraded model outputs always near 0.0 (mode collapse)

**Fix Options**:
```python
# Option 1: Require K-S + Chi-square (both must fail)
if ks_degraded AND chi_square_degraded:
    rollback()  # Only if BOTH statistical tests fail

# Option 2: Increase K-S threshold
# Current: p < 0.0167
# New: p < 0.001 (much stricter)

# Option 3: Remove K-S, only use Chi-square (null rate)
# Simpler, but misses output-shift-only degradation
```

**Status**: ⏳ Decision needed

---

## 🟡 MEDIUM PRIORITY (Important But Not Blocking)

### 4. Sample Size Assumption Mismatch

**Severity**: 🟡 MEDIUM  
**Impact**: Power analysis doesn't match actual traffic patterns  

**Problem**:
- Power analysis assumes 100 req/sec sustained traffic
- Real traffic: likely has peaks/valleys
- During low-traffic windows (10 req/sec), power drops to ~5%

**Evidence**:
```
Load Test Results:
  Target RPS: 100
  Actual RPS: 88 (on synthetic models)
  Real traffic: 50-200 req/sec (estimated)
  
Low traffic scenario (10 req/sec):
  Predictions/min: 600
  Predictions/60s window: 600
  Power for 5% degradation: ~30% (too low)
```

**Fix**:
- Document the traffic volume assumption
- Or increase window size during low-traffic periods
- Or accept detection blind spot for subtle degradation

**Status**: ⏳ Document assumption

---

### 5. DegradedModel Doesn't Match Real Degradation Patterns

**Severity**: 🟡 MEDIUM  
**Impact**: Synthetic tests don't validate real degradation detection  

**Problem**:
- `DegradedMockModel`: Just adds noise + 150ms sleep
- Real degradation: Models trained on bad data, wrong hyperparams, etc.
- Real degradation: Often manifests as higher error rate, not just noise

**Why It Matters**:
```
Synthetic degradation test:
  System: "Can't detect, no clear signal"
  
Real sklearn test:
  System: "100% detection (but 100% FP on stable too)"
  
Problem: Synthetic test doesn't inform real behavior
```

**Status**: ⏳ Use real model degradation in tests

---

### 6. No Active Monitoring of Logging Loss

**Severity**: 🟡 MEDIUM  
**Impact**: Silent failure if Redis goes down  

**Current Behavior**:
```
If Redis unavailable:
  ✓ Predictions still served (champion only)
  ✗ Logging silently drops (fire-and-forget)
  ✗ Detection capability offline (no signal to user)
```

**Why It's Bad**:
- System appears to work but detection is broken
- User doesn't know their rollback capability is offline
- Could miss model degradation during Redis outage

**Fix**:
```python
# Option 1: Alert on logging loss
if redis_health_check() == False:
    logger.error("DETECTION OFFLINE: Redis unavailable")
    send_alert("shadow-deploy detection is broken")

# Option 2: Fail-closed
if redis_health_check() == False:
    return error_response("Detection offline")
    # (break user requests, but know you're broken)

# Option 3: Degrade gracefully
if redis_health_check() == False:
    # Still serve champion, but use fallback detection
    # (e.g., serve-and-compare locally without Redis)
```

**Status**: ⏳ Not implemented

---

### 7. Bonferroni Correction Assumes Test Independence

**Severity**: 🟡 MEDIUM  
**Impact**: Actual family-wise error rate may be higher than 5%  

**Problem**:
```
Three tests: Welch's t-test, K-S, Chi-square
Assumption: Tests are independent
Reality: They use overlapping data (same predictions)
```

**Why Matters**:
- If tests are correlated (likely), Bonferroni is too strict
- Could be: p-threshold needs to be less strict (0.08 instead of 0.0167)
- Or: Actual FP rate is higher than calculated

**Status**: ⏳ Not validated

---

## 🟢 LOW PRIORITY (Nice-to-Have)

### 8. No Production Traffic Calibration

**Severity**: 🟢 LOW (expected for MVP)  
**Impact**: Thresholds not optimized for your traffic  

**What's Needed**:
- Run 100+ real deployments with your models
- Measure actual FP rate on your degradation patterns
- Tune thresholds based on your data

**Status**: ⏳ User responsibility

---

### 9. No A/B Test Integration

**Severity**: 🟢 LOW  
**Impact**: Can't compare champion vs challenger on same requests  

**Current**: Shadow mode only (challenger never served)  
**Could Add**: Split traffic mode (serve challenger to 5% of users)

**Status**: ⏳ Future enhancement

---

### 10. Missing Alerting Integration

**Severity**: 🟢 LOW  
**Impact**: Can't notify teams of rollbacks  

**Missing**:
- Slack/PagerDuty webhook
- Metrics export (Prometheus)
- Dashboard (Grafana)

**Status**: ⏳ Infrastructure work

---

## Summary Table

| Issue | Severity | Blocking | Fix Time | Status |
|-------|----------|----------|----------|--------|
| 100% FP rate on stable | 🔴 CRITICAL | YES | 5-30 min | ⏳ NOT FIXED |
| Detection power (5%) | 🟠 HIGH | YES | 2 hours | ⏳ NOT FIXED |
| K-S over-sensitive | 🟠 HIGH | MAYBE | 30 min | ⏳ DECISION |
| Sample size mismatch | 🟡 MEDIUM | NO | 1 hour | ⏳ DOCUMENT |
| DegradedModel unrealistic | 🟡 MEDIUM | NO | 2 hours | ⏳ NOT FIXED |
| No logging loss alerts | 🟡 MEDIUM | NO | 2 hours | ⏳ NOT FIXED |
| Test independence assumption | 🟡 MEDIUM | NO | 4 hours | ⏳ NOT VALIDATED |
| Production calibration | 🟢 LOW | NO | 4-8 hours | ⏳ USER WORK |
| No A/B integration | 🟢 LOW | NO | 8 hours | ⏳ FUTURE |
| Missing alerting | 🟢 LOW | NO | 3 hours | ⏳ INFRA WORK |

---

## What Must Be Fixed Before Production

```
BLOCKING (DO NOT DEPLOY WITHOUT):
  1. Reduce false positive rate from 100% to <5%
     └─ Increase p_value_threshold (0.05 → 0.01)
     └─ Increase window_seconds (60 → 180)
     └─ Or: Require multiple test failures
  
  2. Validate detection power for your degradation patterns
     └─ Run quick_fpr_test.py on YOUR models
     └─ If detection <50%: increase window or document blind spot

RECOMMENDED BEFORE DEPLOYMENT:
  3. Fix K-S over-sensitivity OR accept false positives
  4. Add logging loss alerts
  5. Document traffic volume assumptions

NICE-TO-HAVE:
  6. Run full production calibration (100+ deployments)
  7. Setup monitoring/alerting infrastructure
```

---

## Next Steps

1. **Fix Issue #1** (30 min max)
   ```python
   # src/config.py
   p_value_threshold: 0.01      # 5x stricter
   degradation_threshold: 0.15  # Higher
   window_seconds: 180          # 3x longer
   ```

2. **Re-run quick_fpr_test.py** (10 min)
   ```bash
   python tests/quick_fpr_test.py
   # Check if FP rate drops to <5%
   ```

3. **Validate on your model** (2-4 hours)
   - Replace sklearn RandomForest with YOUR model
   - Measure actual FP rate and detection rate
   - Adjust thresholds if needed

4. **Then**: Deploy to staging
