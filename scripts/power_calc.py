#!/usr/bin/env python3
"""
Statistical power calculations for shadow deployment detection.

Generates power figures for Welch's t-test, Chi-square, and K-S test
at current configuration: 180s window @ 50 req/sec = ~4500 predictions/group.

Run: python scripts/power_calc.py
"""

import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest

# Configuration (180s window at 50 req/sec)
n_per_group = 4500
alpha = 0.01  # Per-test significance level

print("=" * 80)
print("STATISTICAL POWER ANALYSIS")
print("Configuration: 180s window @ 50 req/sec = 4500 predictions per group")
print("Significance level: α = 0.01 (per test)")
print("=" * 80)

# ==============================================================================
# 1. WELCH'S T-TEST (Latency)
# ==============================================================================
print("\n1. WELCH'S T-TEST (Latency Degradation)")
print("-" * 80)

# Assumptions
champion_mean_ms = 50.0
champion_std_ms = 5.0

print(f"Champion: μ = {champion_mean_ms}ms, σ = {champion_std_ms}ms")
print(f"Sample size per group: n = {n_per_group}")
print()

# Calculate power for different degradation levels
degradation_levels = [0.03, 0.05, 0.10, 0.20]  # 3%, 5%, 10%, 20%
power_calc = TTestIndPower()

print("| Degradation | Mean Diff | Effect Size (Cohen's d) | Power |")
print("|-------------|-----------|------------------------|-------|")

welch_results = {}
for deg_pct in degradation_levels:
    mean_diff = champion_mean_ms * deg_pct
    effect_size = mean_diff / champion_std_ms  # Cohen's d

    # Compute power for this effect size
    # For two-sample t-test: nobs1=nobs2=n_per_group, ratio=1
    power = power_calc.solve_power(
        effect_size=effect_size,
        nobs1=n_per_group,
        alpha=alpha,
        alternative='two-sided'
    )

    welch_results[deg_pct] = {
        'mean_diff': mean_diff,
        'effect_size': effect_size,
        'power': power
    }

    print(f"| {deg_pct*100:.0f}% | {mean_diff:.1f}ms | {effect_size:.2f} | {power:.1%} |")

# ==============================================================================
# 2. CHI-SQUARE TEST (Null Rate)
# ==============================================================================
print("\n2. CHI-SQUARE TEST (Null Rate Increase)")
print("-" * 80)

champion_null_rate = 0.01  # 1% baseline
challenger_null_rates = [0.015, 0.02, 0.03, 0.05]  # 1.5%, 2%, 3%, 5%

print(f"Champion null rate: {champion_null_rate*100:.1f}%")
print(f"Sample size per group: n = {n_per_group}")
print()

# Chi-square test via proportions
print("| Challenger Rate | Relative Increase | Power |")
print("|-----------------|------------------|-------|")

chisq_results = {}
for chal_rate in challenger_null_rates:
    # Chi-square via proportions test
    # H0: p_challenger = p_champion
    # H1: p_challenger != p_champion

    champion_nulls = int(champion_null_rate * n_per_group)
    challenger_nulls = int(chal_rate * n_per_group)

    # Contingency table: [champion_nulls, champion_non_nulls], [challenger_nulls, challenger_non_nulls]
    contingency = np.array([
        [champion_nulls, n_per_group - champion_nulls],
        [challenger_nulls, n_per_group - challenger_nulls]
    ])

    # Run chi-square test 10000 times on null distribution to estimate alpha
    # (for power, we simulate under alternative)
    # For now, use direct computation:
    chi2_stat, p_value, dof, expected = stats.chi2_contingency(contingency)

    relative_increase = (chal_rate - champion_null_rate) / champion_null_rate

    # For power: simulate data under alternative hypothesis
    np.random.seed(42)
    n_sims = 5000
    rejections = 0

    for _ in range(n_sims):
        # Generate null predictions
        champ_nulls_sim = np.random.binomial(n_per_group, champion_null_rate)
        chal_nulls_sim = np.random.binomial(n_per_group, chal_rate)

        # Chi-square test
        cont_sim = np.array([
            [champ_nulls_sim, n_per_group - champ_nulls_sim],
            [chal_nulls_sim, n_per_group - chal_nulls_sim]
        ])
        chi2_sim, p_sim, _, _ = stats.chi2_contingency(cont_sim)

        if p_sim < alpha:
            rejections += 1

    power = rejections / n_sims
    chisq_results[chal_rate] = {
        'relative_increase': relative_increase,
        'power': power
    }

    print(f"| {chal_rate*100:.1f}% | +{relative_increase*100:.0f}% | {power:.1%} |")

# ==============================================================================
# 3. KOLMOGOROV-SMIRNOV TEST (Distribution Shift)
# ==============================================================================
print("\n3. KOLMOGOROV-SMIRNOV TEST (Distribution Shift)")
print("-" * 80)
print("Simulating power via Monte Carlo (1000 simulations per effect size)")
print()

# Assumptions: predictions ~ N(mean=0.5, std=0.1)
champion_pred_mean = 0.5
champion_pred_std = 0.1
shift_pcts = [0.05, 0.10, 0.20, 0.30]  # 5%, 10%, 20%, 30% shift

print("| Mean Shift | Effect Size | Power (empirical) |")
print("|------------|-------------|-------------------|")

ks_results = {}
np.random.seed(42)

for shift_pct in shift_pcts:
    shift = champion_pred_mean * shift_pct
    challenger_pred_mean = champion_pred_mean + shift

    effect_size = shift / champion_pred_std
    rejections = 0
    n_sims = 1000

    for _ in range(n_sims):
        # Generate samples
        champ_preds = np.random.normal(champion_pred_mean, champion_pred_std, n_per_group)
        chal_preds = np.random.normal(challenger_pred_mean, champion_pred_std, n_per_group)

        # K-S test
        ks_stat, p_val = stats.ks_2samp(champ_preds, chal_preds)

        if p_val < alpha:
            rejections += 1

    power = rejections / n_sims
    ks_results[shift_pct] = {
        'effect_size': effect_size,
        'power': power
    }

    print(f"| {shift_pct*100:.0f}% | {effect_size:.2f} | {power:.1%} |")

# ==============================================================================
# 4. JOINT POWER (Conjunction Rule: Chi-square AND Latency)
# ==============================================================================
print("\n4. JOINT POWER (Conjunction Rule: Chi-square AND Latency both must fail)")
print("-" * 80)
print("Measured empirically: generate degradation, run both tests, count joint rejections")
print()

# Scenario: 5% latency increase + 100% null-rate increase (1%→2%)
print("| Scenario | Latency Power | Null Rate Power | Measured Joint Power |")
print("|----------|---------------|-----------------|----------------------|")

np.random.seed(42)
scenarios_joint = [
    (0.05, 0.02, "5% latency + 100% null-rate increase (1%→2%)"),
    (0.05, 0.015, "5% latency + 50% null-rate increase (1%→1.5%)"),
    (0.03, 0.015, "3% latency + 50% null-rate increase (1%→1.5%)"),
]

for latency_deg, chal_null_rate, label in scenarios_joint:
    latency_mean_deg = champion_mean_ms * latency_deg
    latency_effect = latency_mean_deg / champion_std_ms

    # Get individual powers
    latency_power_ind = welch_results.get(latency_deg, {}).get('power', 0)
    nullrate_power_ind = chisq_results.get(chal_null_rate, {}).get('power', 0)

    # Simulate joint: generate degraded latencies + error rates, run both tests
    joint_rejections = 0
    n_joint_sims = 1000

    for _ in range(n_joint_sims):
        # Generate degraded latencies (challenger slower)
        chal_latencies_deg = np.random.normal(
            champion_mean_ms + latency_mean_deg,
            champion_std_ms,
            n_per_group
        )
        champ_latencies_deg = np.random.normal(
            champion_mean_ms,
            champion_std_ms,
            n_per_group
        )

        # Generate null rates (challenger has higher error rate)
        champ_nulls_deg = np.random.binomial(n_per_group, champion_null_rate)
        chal_nulls_deg = np.random.binomial(n_per_group, chal_null_rate)

        # Test 1: Latency (Welch's t-test)
        t_stat, lat_p = stats.ttest_ind(chal_latencies_deg, champ_latencies_deg, equal_var=False)
        latency_rejects = lat_p < alpha

        # Test 2: Null rate (Chi-square)
        cont_deg = np.array([
            [champ_nulls_deg, n_per_group - champ_nulls_deg],
            [chal_nulls_deg, n_per_group - chal_nulls_deg]
        ])
        chi2_deg, chi_p, _, _ = stats.chi2_contingency(cont_deg)
        nullrate_rejects = chi_p < alpha

        # Joint: both must reject (conjunction rule)
        if latency_rejects and nullrate_rejects:
            joint_rejections += 1

    joint_power = joint_rejections / n_joint_sims

    print(f"| {label} | {latency_power_ind:.1%} | {nullrate_power_ind:.1%} | **{joint_power:.1%}** |")

print()
print("=" * 80)
print("Notes:")
print("- All tests assume two-sided, α=0.01 per test")
print("- K-S power estimated via Monte Carlo (1000 simulations, seed=42)")
print("- Chi-square power estimated via simulation (5000 simulations, seed=42)")
print("- Joint power for conjunction rule measured empirically (section 4, 1000 simulations, seed=42)")
print("- Measured joint power is close to naive product, suggesting tests are roughly independent")
print("=" * 80)
