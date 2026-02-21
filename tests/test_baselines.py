"""
Tests for baseline methods.
Verifies all baselines can be instantiated and run,
and that UQ-capable baselines produce valid variance estimates.
"""

import numpy as np
import pytest

from probmc.benchmarks.baselines import Baseline, get_baseline_class, list_baselines
from probmc.benchmarks.datasets import generate_synthetic_data
from probmc.benchmarks.experiments import AccuracyExperiment


@pytest.fixture
def test_data():
    """Small synthetic dataset for baseline testing."""
    return generate_synthetic_data(
        n_rows=50, n_cols=30, rank=5,
        missing_ratio=0.3, pattern="mcar", random_state=42
    )


@pytest.mark.parametrize("method", list_baselines())
def test_baseline(method, test_data):
    """Test that each baseline can run."""
    X, M = test_data
    config = {"method": method, "dataset": (X, M)}

    try:
        exp = AccuracyExperiment.from_config(config, random_state=42)
        result = exp.run(use_test_split=False)

        assert result is not None
        assert "rmse" in result.metrics
        assert np.isfinite(result.metrics["rmse"])
    except Exception as e:
        pytest.fail(f"Baseline '{method}' failed: {e}")


# ---------------------------------------------------------------------------
# UQ capability tests
# ---------------------------------------------------------------------------

# Methods that are NOT expected to support UQ
NON_UQ_METHODS = [m for m in list_baselines() if m not in ("pmf", "bpmf")]


@pytest.mark.parametrize("method", NON_UQ_METHODS)
def test_supports_uq_default(method, test_data):
    """Non-probabilistic baselines should report supports_uq() == False."""
    X, M = test_data
    cls = get_baseline_class(method)
    model = cls(random_state=42)
    assert model.supports_uq() is False
    assert model.get_variance(M) is None


def test_pmf_uq(test_data):
    """PMF should support UQ and produce a constant (homoscedastic) variance matrix."""
    X, M = test_data
    cls = get_baseline_class("pmf")
    model = cls(rank=5, max_iter=20, random_state=42)
    model.fit(X, M)

    assert model.supports_uq() is True

    variance = model.get_variance(M)
    assert variance is not None
    assert variance.shape == X.shape
    # PMF variance is homoscedastic (constant)
    assert np.all(variance == variance[0, 0])
    # Variance should be positive and finite
    assert np.all(variance > 0)
    assert np.all(np.isfinite(variance))


def test_bpmf_uq(test_data):
    """BPMF should support UQ and produce per-entry posterior variance."""
    X, M = test_data
    cls = get_baseline_class("bpmf")
    model = cls(rank=5, burnin=5, nsamples=10, random_state=42)
    model.fit(X, M)

    assert model.supports_uq() is True

    variance = model.get_variance(M)
    assert variance is not None
    assert variance.shape == X.shape
    # Variance should be non-negative and finite
    assert np.all(variance >= 0)
    assert np.all(np.isfinite(variance))
    # BPMF should have per-entry (heteroscedastic) variance -- not all identical
    assert not np.all(variance == variance[0, 0]), (
        "BPMF variance should be heteroscedastic (per-entry), not constant"
    )


# ---------------------------------------------------------------------------
# UQExperiment integration tests
# ---------------------------------------------------------------------------


def test_uq_experiment_baseline_pmf(test_data):
    """UQExperiment baseline path: PMF produces valid UQ metrics."""
    from probmc.benchmarks.experiments import UQExperiment

    X, M = test_data
    config = {"method": "pmf", "dataset": (X, M), "rank": 5, "max_iter": 20}
    exp = UQExperiment.from_config(config, random_state=42)
    result = exp.run(use_test_split=False)

    assert result is not None
    # Should produce standard accuracy metrics
    assert "rmse" in result.metrics
    assert np.isfinite(result.metrics["rmse"])
    # Should produce UQ-specific metrics (from compute_all_metrics with X_var)
    assert "calibration_error" in result.metrics
    assert "coverage_95" in result.metrics
    # Variance summary should be present
    assert "mean_variance" in result.metrics
    assert result.metrics["mean_variance"] > 0
    # Metadata should indicate baseline
    assert result.metadata["category"] == "baseline_uq"
    assert result.metadata["method"] == "pmf"


def test_uq_experiment_probmc(test_data):
    """UQExperiment ProbMC path: ProbMC produces valid UQ metrics."""
    from probmc.benchmarks.experiments import UQExperiment

    X, M = test_data
    config = {
        "dataset": (X, M),
        "structure": "linear",
        "residual": "iterative_svd",
        "rank": 5,
        "max_iter": 5,
    }
    exp = UQExperiment.from_config(config, random_state=42)
    result = exp.run(use_test_split=False)

    assert result is not None
    # Should produce standard accuracy metrics
    assert "rmse" in result.metrics
    assert np.isfinite(result.metrics["rmse"])
    # Should produce UQ-specific metrics
    assert "calibration_error" in result.metrics
    assert "coverage_95" in result.metrics
    # Variance summary should be present
    assert "mean_variance" in result.metrics
    assert result.metrics["mean_variance"] > 0
    # Metadata should indicate ProbMC
    assert result.metadata["category"] == "probmc"
    assert result.metadata["estimate_variance"] is True
