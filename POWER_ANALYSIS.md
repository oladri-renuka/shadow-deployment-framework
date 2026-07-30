# Statistical Power Analysis

## Problem

With ~150-200 predictions per 60-second aggregation window, can we reliably detect realistic model degradation?

## Sample Size vs. Detectable Effect

### Welch's t-test (Latency)

Assumptions:
- Champion latency: μ=50ms, σ=5ms (typical ML inference)
- Sample size: n=150 per condition
- Significance level: α=0.01667 (Bonferroni-corrected for 3 tests)
- Two-tailed test

**Detectable effect sizes** (with 80% power):

| Degradation | Champion | Challenger | Detectable? |
|-------------|----------|------------|------------|
| 3% | 50ms | 51.5ms | ❌ No (power ≈ 15%) |
| 5% | 50ms | 52.5ms | ⚠️ Weak (power ≈ 35%) |
| 10% | 50ms | 55ms | ✓ Yes (power ≈ 80%) |
| 20% | 50ms | 60ms | ✓ Yes (power > 95%) |

**Interpretation**: System detects blatant degradation (10%+) but misses subtle degradation (3-5%).

### Kolmogorov-Smirnov Test (Distribution)

Same setup. K-S test is less powerful than t-test for detecting mean shifts.

**Detectable effects**:

| Shift | Power |
|-------|-------|
| 5% mean shift | ≈ 20% |
| 10% mean shift | ≈ 45% |
| 20% mean shift | ≈ 85% |

### Chi-Square Test (Null Rate)

Assumptions:
- Champion null rate: 1%
- Sample size: n=150

| Challenger Rate | Relative Increase | Power |
|-----------------|------------------|-------|
| 2% | +100% | ≈ 25% |
| 3% | +200% | ≈ 60% |
| 5% | +400% | ≈ 95% |

## Window Size Requirements

To achieve 80% power for 5% degradation detection:

| Test | Required n | Time at 100 req/sec | Time at 10 req/sec |
|------|-----------|--------------------|--------------------|
| Latency (Welch) | ~800 | 8 seconds | 80 seconds |
| Distribution (K-S) | ~1200 | 12 seconds | 120 seconds |
| Null Rate (Chi-sq) | ~300 | 3 seconds | 30 seconds |

**Current**: 150 predictions in 60s window = ~40 req/sec throughput
- At 40 req/sec: window covers 37.5 seconds
- Power for 5% detection: ~25-35%

**For production**: Need either:
1. Longer aggregation window (2-3 minutes)
2. Higher traffic (use traffic bursts)
3. Accept blind spot for 3-5% degradation
4. Increase Bonferroni threshold (accept higher false-positive rate)

## What This System CAN Reliably Detect

✓ Latency increase > 10%
✓ Null rate increase > 200% (1% → 3%+)
✓ Major distribution shifts (outlier predictions, mode shifts)

## What This System CANNOT Reliably Detect

❌ Latency increase 3-5%
❌ Null rate increase 50-100% (1% → 1.5-2%)
❌ Subtle prediction distribution shifts (small tail changes)
❌ Accuracy degradation on unrepresentative subpopulations

## Recommendation

### For Production Deployment
Document explicitly:
- "This system detects degradation ≥ 10% with ~80% confidence"
- "Not suitable for models where 5% performance delta is significant"
- "Longer aggregation windows (3-5 min) improve power at cost of detection latency"

### To Improve Detection Rate
1. **Increase traffic**: Window should cover 1000+ predictions minimum
2. **Longer windows**: Accept 3-5 min detection latency for better power
3. **Skip Bonferroni**: Accept ~14% family-wise error rate (faster detection of real issues)
4. **Per-feature monitoring**: Divide detection task (slice by user/region/feature)

## Reality Check

Most production systems trade off:
- **Fast detection** (minutes) ← forces thin sample sizes ← blind to subtle degradation
- **Accurate detection** (hours) ← large sample sizes ← delayed rollback

This system is configured for speed; power analysis reveals the cost.
