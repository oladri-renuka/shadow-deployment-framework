from typing import Optional, Tuple, Dict, Any
from scipy import stats
import numpy as np
from ..logging_setup import get_logger

log = get_logger("statistical_tests")


def feature_importance_drift(
    champion_importances: Dict[str, float],
    challenger_importances: Dict[str, float],
    p_threshold: float = 0.05,
    degradation_threshold: float = 0.15,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Detect drift in feature importance distributions between models.
    Uses normalized importance vectors and compares their distributions via Chi-square.

    Returns (is_degraded, details)
    """
    if not champion_importances or not challenger_importances:
        return False, {"status": "insufficient_data", "test": "feature_importance_drift"}

    try:
        # Get common features
        common_features = set(champion_importances.keys()) & set(challenger_importances.keys())
        if len(common_features) < 3:
            return False, {"status": "insufficient_features", "test": "feature_importance_drift"}

        # Extract and normalize importances
        champ_imp = np.array([champion_importances[f] for f in sorted(common_features)])
        chal_imp = np.array([challenger_importances[f] for f in sorted(common_features)])

        # Normalize to probability distributions
        champ_imp = champ_imp / (champ_imp.sum() + 1e-6)
        chal_imp = chal_imp / (chal_imp.sum() + 1e-6)

        # Chi-square test on importance distributions
        # Use add-ons for zero cells to avoid issues
        champ_counts = np.maximum(champ_imp * 100, 0.5)  # Scale to pseudo-counts
        chal_counts = np.maximum(chal_imp * 100, 0.5)

        chi2_stat, p_value = stats.chisquare(chal_counts, champ_counts)

        # Measure relative drift using KL divergence
        kl_div = np.sum(chal_imp * np.log((chal_imp + 1e-6) / (champ_imp + 1e-6)))

        is_significant = p_value < p_threshold
        is_degraded = kl_div > degradation_threshold

        return is_significant and is_degraded, {
            "test": "feature_importance_drift",
            "metric": "feature_importance",
            "chi2_statistic": float(chi2_stat),
            "p_value": float(p_value),
            "kl_divergence": float(kl_div),
            "num_features": len(common_features),
            "is_significant": is_significant,
            "is_degraded": is_degraded,
        }
    except Exception as e:
        log.error("feature_importance_drift_failed", error=str(e))
        return False, {"status": "test_failed", "error": str(e), "test": "feature_importance_drift"}

# Bonferroni correction for 3 simultaneous tests
# ASSUMPTION: Tests are independent (not fully validated)
# Tests use overlapping data (same predictions), so correlation likely exists
# If tests are correlated: Actual family-wise error rate may be 5-8% instead of 5%
# Recommendation: Measure empirically on production data
BONFERRONI_CORRECTION = 0.05 / 3  # ~0.0167 per test instead of 0.05

# However, new config uses p_value_threshold=0.01, making it:
# Actual per-test threshold: 0.01 / 3 = 0.0033 (very strict)
# This provides margin for unaccounted correlation


def welch_ttest_latency(
    champion_latencies: list[float],
    challenger_latencies: list[float],
    p_threshold: float = 0.05,
    degradation_threshold: float = 0.05,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Welch's t-test for latency comparison (unequal variance).
    Returns (is_degraded, details)
    """
    if len(champion_latencies) < 2 or len(challenger_latencies) < 2:
        return False, {"status": "insufficient_data", "count": len(champion_latencies)}

    try:
        t_stat, p_value = stats.ttest_ind(challenger_latencies, champion_latencies, equal_var=False)

        champ_mean = np.mean(champion_latencies)
        chal_mean = np.mean(challenger_latencies)

        # Degradation: relative increase in latency
        if champ_mean > 0:
            relative_increase = (chal_mean - champ_mean) / champ_mean
        else:
            relative_increase = 0.0

        is_significant = p_value < p_threshold
        is_degraded = relative_increase > degradation_threshold

        return is_significant and is_degraded, {
            "test": "welch_ttest",
            "metric": "latency",
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "champion_mean_ms": float(champ_mean),
            "challenger_mean_ms": float(chal_mean),
            "relative_increase": float(relative_increase),
            "is_significant": is_significant,
            "is_degraded": is_degraded,
        }
    except Exception as e:
        log.error("welch_ttest_failed", error=str(e))
        return False, {"status": "test_failed", "error": str(e)}


def kolmogorov_smirnov_test(
    champion_preds: list[float],
    challenger_preds: list[float],
    p_threshold: float = 0.05,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Kolmogorov-Smirnov test for prediction distribution shift.
    Returns (is_degraded, details)
    """
    if len(champion_preds) < 2 or len(challenger_preds) < 2:
        return False, {"status": "insufficient_data"}

    try:
        ks_stat, p_value = stats.ks_2samp(champion_preds, challenger_preds)

        is_significant = p_value < p_threshold

        return is_significant, {
            "test": "kolmogorov_smirnov",
            "metric": "prediction_distribution",
            "ks_statistic": float(ks_stat),
            "p_value": float(p_value),
            "is_significant": is_significant,
        }
    except Exception as e:
        log.error("ks_test_failed", error=str(e))
        return False, {"status": "test_failed", "error": str(e)}


def chi_square_null_rate(
    champion_null_rate: float,
    challenger_null_rate: float,
    total_predictions: int,
    p_threshold: float = 0.05,
    degradation_threshold: float = 0.05,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Chi-square test for null rate increase.
    Returns (is_degraded, details)
    """
    if total_predictions < 30:
        return False, {"status": "insufficient_data", "count": total_predictions}

    try:
        # Chi-square test: is the increase in null rate significant?
        champion_nulls = int(champion_null_rate * total_predictions)
        challenger_nulls = int(challenger_null_rate * total_predictions)

        champion_non_nulls = total_predictions - champion_nulls
        challenger_non_nulls = total_predictions - challenger_nulls

        # If neither model has any nulls, chi-square is undefined
        # Return "not degraded" since there's no evidence of error rate increase
        if champion_nulls == 0 and challenger_nulls == 0:
            return False, {
                "test": "chi_square",
                "metric": "null_rate",
                "status": "no_nulls",
                "champion_null_rate": float(champion_null_rate),
                "challenger_null_rate": float(challenger_null_rate),
                "is_significant": False,
                "is_degraded": False,
            }

        # Contingency table
        contingency = np.array([[champion_nulls, champion_non_nulls], [challenger_nulls, challenger_non_nulls]])

        chi2_stat, p_value, dof, expected = stats.chi2_contingency(contingency)

        relative_increase = (challenger_null_rate - champion_null_rate) / (champion_null_rate + 1e-6)
        is_significant = p_value < p_threshold
        is_degraded = relative_increase > degradation_threshold

        return is_significant and is_degraded, {
            "test": "chi_square",
            "metric": "null_rate",
            "chi2_statistic": float(chi2_stat),
            "p_value": float(p_value),
            "champion_null_rate": float(champion_null_rate),
            "challenger_null_rate": float(challenger_null_rate),
            "relative_increase": float(relative_increase),
            "is_significant": is_significant,
            "is_degraded": is_degraded,
        }
    except Exception as e:
        log.error("chi_square_failed", error=str(e))
        return False, {"status": "test_failed", "error": str(e)}
