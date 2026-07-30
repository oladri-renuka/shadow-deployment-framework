"""
Unit tests for model serving (no Redis required).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.mock import LinearMockModel, DegradedMockModel
from src.models.registry import ModelRegistry


def test_linear_model():
    """Test linear mock model."""
    model = LinearMockModel(version="v1.0", feature_count=10)

    features = {f"feature_{i}": float(i) * 0.1 for i in range(10)}
    result = model.predict(features)

    print("\nTest: Linear mock model")
    print(f"  Version: {model.version}")
    print(f"  Prediction: {result.value:.4f}")
    print(f"  Latency: {result.latency_ms:.2f}ms")
    print(f"  Is null: {result.is_null}")
    print(f"  Total predictions: {model.total_predictions}")

    assert result.value is not None, "Should produce a prediction"
    assert result.latency_ms > 0, "Should have non-zero latency"
    assert not result.is_null, "Should not be null"
    assert model.total_predictions == 1, "Should track prediction count"
    print("  ✓ PASS")


def test_degraded_model():
    """Test degraded mock model has higher latency."""
    normal_model = LinearMockModel(version="v1.0", feature_count=10)
    degraded_model = DegradedMockModel(version="v2.0", feature_count=10)

    features = {f"feature_{i}": float(i) * 0.1 for i in range(10)}

    # Run multiple predictions
    latencies_normal = []
    latencies_degraded = []

    for _ in range(10):
        normal_result = normal_model.predict(features)
        degraded_result = degraded_model.predict(features)

        latencies_normal.append(normal_result.latency_ms)
        latencies_degraded.append(degraded_result.latency_ms)

    avg_normal = sum(latencies_normal) / len(latencies_normal)
    avg_degraded = sum(latencies_degraded) / len(latencies_degraded)
    ratio = avg_degraded / avg_normal if avg_normal > 0 else 1

    print("\nTest: Degraded model latency increase")
    print(f"  Normal model latency: {avg_normal:.2f}ms")
    print(f"  Degraded model latency: {avg_degraded:.2f}ms")
    print(f"  Ratio: {ratio:.1f}x")

    assert avg_degraded > avg_normal, "Degraded model should be slower"
    assert ratio > 1.5, "Degradation should be significant (>1.5x)"
    print("  ✓ PASS")


def test_model_registry():
    """Test model registry champion/challenger management."""
    registry = ModelRegistry()

    # No models initially
    assert registry.get_champion() is None
    assert registry.get_challenger() is None
    assert not registry.has_challenger()

    # Load champion
    champion = LinearMockModel(version="v1.0")
    registry.set_champion(champion)

    assert registry.get_champion() is not None
    assert registry.get_champion().version == "v1.0"
    assert not registry.has_challenger()

    # Load challenger
    challenger = LinearMockModel(version="v2.0")
    registry.set_challenger(challenger)

    assert registry.has_challenger()
    assert registry.get_challenger().version == "v2.0"
    assert registry.get_champion().version == "v1.0"  # Champion unchanged

    # Promote challenger
    registry.promote_challenger()

    assert registry.get_champion().version == "v2.0"  # Now champion
    assert registry.get_challenger() is None  # No more challenger

    print("\nTest: Model registry")
    print("  ✓ PASS")


def test_model_metadata():
    """Test model metadata tracking."""
    model = LinearMockModel(version="v1.0", feature_count=10)

    # Get metadata before predictions
    metadata = model.metadata
    assert metadata.version == "v1.0"
    assert metadata.feature_count == 10
    assert metadata.total_predictions == 0
    assert metadata.last_prediction_at is None

    # Make predictions
    features = {f"feature_{i}": float(i) * 0.1 for i in range(10)}
    for _ in range(5):
        model.predict(features)

    # Get updated metadata
    metadata = model.metadata
    assert metadata.total_predictions == 5
    assert metadata.last_prediction_at is not None

    print("\nTest: Model metadata tracking")
    print(f"  Predictions: {metadata.total_predictions}")
    print(f"  Last prediction: {metadata.last_prediction_at}")
    print("  ✓ PASS")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("MODEL SERVING - UNIT TESTS")
    print("=" * 60)

    try:
        test_linear_model()
        test_degraded_model()
        test_model_registry()
        test_model_metadata()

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
