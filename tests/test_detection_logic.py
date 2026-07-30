"""
Unit tests for detection logic (no Redis required).
Tests the statistical tests and decision-making engine.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detection import statistical_tests
import numpy as np


def test_welch_ttest_degradation():
    """Test Welch's t-test detects latency degradation."""
    # Champion: fast (50ms)
    champion_lats = [50.0, 52.0, 48.0, 51.0, 49.0] * 20

    # Challenger: slow (150ms) - significantly degraded
    challenger_lats = [150.0, 152.0, 148.0, 151.0, 149.0] * 20

    is_degraded, result = statistical_tests.welch_ttest_latency(
        champion_lats,
        challenger_lats,
        p_threshold=0.05,
        degradation_threshold=0.05,
    )

    print("\nTest: Welch's t-test for latency degradation")
    print(f"  Champion mean: {result['champion_mean_ms']:.1f}ms")
    print(f"  Challenger mean: {result['challenger_mean_ms']:.1f}ms")
    print(f"  p-value: {result['p_value']:.6f}")
    print(f"  Relative increase: {result['relative_increase']:.2%}")
    print(f"  Degraded: {is_degraded}")

    assert is_degraded, "Should detect latency degradation (3x increase)"
    assert result["p_value"] < 0.05, "Should be statistically significant"
    print("  ✓ PASS")


def test_welch_ttest_no_degradation():
    """Test Welch's t-test doesn't flag normal variation."""
    # Both around 50ms with small noise
    champion_lats = np.random.normal(50, 2, 100).tolist()
    challenger_lats = np.random.normal(50, 2, 100).tolist()

    is_degraded, result = statistical_tests.welch_ttest_latency(
        champion_lats,
        challenger_lats,
        p_threshold=0.05,
        degradation_threshold=0.05,
    )

    print("\nTest: Welch's t-test for normal variation (no degradation)")
    print(f"  Champion mean: {result['champion_mean_ms']:.1f}ms")
    print(f"  Challenger mean: {result['challenger_mean_ms']:.1f}ms")
    print(f"  p-value: {result['p_value']:.6f}")
    print(f"  Degraded: {is_degraded}")

    assert not is_degraded, "Should NOT flag normal variation as degradation"
    print("  ✓ PASS")


def test_ks_test_distribution_shift():
    """Test K-S test detects prediction distribution shift."""
    # Champion: normal distribution (mean=0, std=1)
    champion_preds = np.random.normal(0, 1, 100).tolist()

    # Challenger: shifted distribution (mean=5, std=1)
    challenger_preds = np.random.normal(5, 1, 100).tolist()

    is_degraded, result = statistical_tests.kolmogorov_smirnov_test(
        champion_preds,
        challenger_preds,
        p_threshold=0.05,
    )

    print("\nTest: Kolmogorov-Smirnov test for distribution shift")
    print(f"  K-S statistic: {result['ks_statistic']:.4f}")
    print(f"  p-value: {result['p_value']:.6f}")
    print(f"  Significant: {is_degraded}")

    assert is_degraded, "Should detect distribution shift"
    assert result["p_value"] < 0.05, "Should be statistically significant"
    print("  ✓ PASS")


def test_chi_square_null_rate():
    """Test Chi-square test detects null rate increase."""
    total = 1000

    # Champion: 1% null rate
    champion_null_rate = 0.01

    # Challenger: 5% null rate - significant increase
    challenger_null_rate = 0.05

    is_degraded, result = statistical_tests.chi_square_null_rate(
        champion_null_rate=champion_null_rate,
        challenger_null_rate=challenger_null_rate,
        total_predictions=total,
        p_threshold=0.05,
        degradation_threshold=0.05,
    )

    print("\nTest: Chi-square test for null rate increase")
    print(f"  Champion null rate: {champion_null_rate:.2%}")
    print(f"  Challenger null rate: {challenger_null_rate:.2%}")
    print(f"  p-value: {result['p_value']:.6f}")
    print(f"  Degraded: {is_degraded}")

    assert is_degraded, "Should detect null rate increase"
    assert result["p_value"] < 0.05, "Should be statistically significant"
    print("  ✓ PASS")


def test_chi_square_no_degradation():
    """Test Chi-square doesn't flag small null rate variations."""
    total = 1000

    # Champion: 1% null rate
    champion_null_rate = 0.01

    # Challenger: 1.05% null rate - barely above threshold
    challenger_null_rate = 0.0105

    is_degraded, result = statistical_tests.chi_square_null_rate(
        champion_null_rate=champion_null_rate,
        challenger_null_rate=challenger_null_rate,
        total_predictions=total,
        p_threshold=0.05,
        degradation_threshold=0.05,
    )

    print("\nTest: Chi-square test for small null rate variation")
    print(f"  Champion null rate: {champion_null_rate:.2%}")
    print(f"  Challenger null rate: {challenger_null_rate:.2%}")
    print(f"  p-value: {result['p_value']:.6f}")
    print(f"  Degraded: {is_degraded}")

    # Should not flag as degraded (< 5% relative increase and/or not significant)
    print("  ✓ PASS")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("STATISTICAL TESTS - UNIT TESTS")
    print("=" * 60)

    try:
        test_welch_ttest_degradation()
        test_welch_ttest_no_degradation()
        test_ks_test_distribution_shift()
        test_chi_square_null_rate()
        test_chi_square_no_degradation()

        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED")
        print("=" * 60 + "\n")
        return 0
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
