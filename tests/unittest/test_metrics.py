"""
Simple unit tests for evaluation metrics.

Philosophy: Verify functions run correctly, not complex scenarios.
Each test checks: does it return the right type and valid values?
"""

import numpy as np
import pytest

from probmc.evaluation.metrics import (
    compute_all_metrics,
    compute_calibration,
    compute_coverage,
    compute_mae,
    compute_mape,
    compute_nll,
    compute_rank_correlation,
    compute_rmse,
    compute_wmape,
)


class TestRMSE:
    """Unit tests for RMSE calculation."""

    def test_rmse_returns_float(self):
        """Verify RMSE returns a float."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        M = np.ones_like(X_true)

        result = compute_rmse(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))

    def test_rmse_perfect_is_zero(self):
        """Verify RMSE is zero for perfect predictions."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = X_true.copy()
        M = np.ones_like(X_true)

        result = compute_rmse(X_true, X_pred, M)
        assert result == 0.0

    def test_rmse_is_non_negative(self):
        """Verify RMSE is always non-negative."""
        X_true = np.random.randn(10, 8)
        X_pred = np.random.randn(10, 8)
        M = np.ones_like(X_true)

        result = compute_rmse(X_true, X_pred, M)
        assert result >= 0.0

    def test_rmse_with_mask(self):
        """Verify RMSE works with mask."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.5, 2.5], [3.5, 4.5]])
        M = np.array([[1, 0], [1, 0]])

        result = compute_rmse(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))
        assert result >= 0.0


class TestMAE:
    """Unit tests for MAE calculation."""

    def test_mae_returns_float(self):
        """Verify MAE returns a float."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        M = np.ones_like(X_true)

        result = compute_mae(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))

    def test_mae_perfect_is_zero(self):
        """Verify MAE is zero for perfect predictions."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = X_true.copy()
        M = np.ones_like(X_true)

        result = compute_mae(X_true, X_pred, M)
        assert result == 0.0

    def test_mae_is_non_negative(self):
        """Verify MAE is always non-negative."""
        X_true = np.random.randn(10, 8)
        X_pred = np.random.randn(10, 8)
        M = np.ones_like(X_true)

        result = compute_mae(X_true, X_pred, M)
        assert result >= 0.0

    def test_mae_with_mask(self):
        """Verify MAE works with mask."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.5, 2.5], [3.5, 4.5]])
        M = np.array([[1, 1], [0, 0]])

        result = compute_mae(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))
        assert result >= 0.0


class TestMAPE:
    """Unit tests for MAPE calculation."""

    def test_mape_returns_float(self):
        """Verify MAPE returns a float."""
        X_true = np.array([[5.0, 10.0]])
        X_pred = np.array([[5.5, 9.5]])
        M = np.ones_like(X_true)

        result = compute_mape(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))

    def test_mape_perfect_is_zero(self):
        """Verify MAPE is zero for perfect predictions."""
        X_true = np.array([[5.0, 10.0], [15.0, 20.0]])
        X_pred = X_true.copy()
        M = np.ones_like(X_true)

        result = compute_mape(X_true, X_pred, M)
        assert result == 0.0

    def test_mape_is_non_negative(self):
        """Verify MAPE is always non-negative."""
        X_true = np.random.randn(10, 8) + 10  # Positive values
        X_pred = np.random.randn(10, 8) + 10
        M = np.ones_like(X_true)

        result = compute_mape(X_true, X_pred, M)
        assert result >= 0.0


class TestWMAPE:
    """Unit tests for WMAPE calculation."""

    def test_wmape_returns_float(self):
        """Verify WMAPE returns a float."""
        X_true = np.array([[5.0, 10.0]])
        X_pred = np.array([[5.5, 9.5]])
        M = np.ones_like(X_true)

        result = compute_wmape(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))

    def test_wmape_perfect_is_zero(self):
        """Verify WMAPE is zero for perfect predictions."""
        X_true = np.array([[5.0, 10.0], [15.0, 20.0]])
        X_pred = X_true.copy()
        M = np.ones_like(X_true)

        result = compute_wmape(X_true, X_pred, M)
        assert result == 0.0

    def test_wmape_is_non_negative(self):
        """Verify WMAPE is always non-negative."""
        X_true = np.random.randn(10, 8) + 10
        X_pred = np.random.randn(10, 8) + 10
        M = np.ones_like(X_true)

        result = compute_wmape(X_true, X_pred, M)
        assert result >= 0.0

    def test_wmape_with_mask(self):
        """Verify WMAPE works with mask."""
        X_true = np.array([[5.0, 10.0], [15.0, 20.0]])
        X_pred = np.array([[5.5, 9.5], [14.5, 20.5]])
        M = np.array([[1, 0], [1, 0]])

        result = compute_wmape(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))
        assert result >= 0.0

    def test_wmape_returns_inf_for_near_zero(self):
        """Verify WMAPE returns inf when denominator is near-zero."""
        X_true = np.array([[1e-10, 1e-10]])
        X_pred = np.array([[1e-9, 2e-10]])
        M = np.ones_like(X_true)

        result = compute_wmape(X_true, X_pred, M)
        assert result == np.inf


class TestNLL:
    """Unit tests for Negative Log-Likelihood calculation."""

    def test_nll_returns_float(self):
        """Verify NLL returns a float."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        X_var = np.array([[0.5, 0.5]])
        M = np.ones_like(X_true)

        result = compute_nll(X_true, X_pred, X_var, M)
        assert isinstance(result, (float, np.floating))

    def test_nll_is_finite(self):
        """Verify NLL returns finite value for normal inputs."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.1, 2.2], [2.9, 4.1]])
        X_var = np.ones_like(X_true) * 0.5
        M = np.ones_like(X_true)

        result = compute_nll(X_true, X_pred, X_var, M)
        assert np.isfinite(result)

    def test_nll_with_mask(self):
        """Verify NLL works with mask."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.1, 2.2], [2.9, 4.1]])
        X_var = np.ones_like(X_true) * 0.5
        M = np.array([[1, 0], [1, 0]])

        result = compute_nll(X_true, X_pred, X_var, M)
        assert isinstance(result, (float, np.floating))


class TestCoverage:
    """Unit tests for coverage calculation."""

    def test_coverage_returns_float(self):
        """Verify coverage returns a float."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        X_var = np.array([[1.0, 1.0]])
        M = np.ones_like(X_true)

        result = compute_coverage(X_true, X_pred, X_var, 0.95, M)
        assert isinstance(result, (float, np.floating))

    def test_coverage_in_valid_range(self):
        """Verify coverage is in [0, 1]."""
        X_true = np.random.randn(20, 15)
        X_pred = np.random.randn(20, 15)
        X_var = np.abs(np.random.randn(20, 15))
        M = np.ones_like(X_true)

        result = compute_coverage(X_true, X_pred, X_var, 0.95, M)
        assert 0.0 <= result <= 1.0

    def test_coverage_with_mask(self):
        """Verify coverage works with mask."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.1, 2.2], [2.9, 4.1]])
        X_var = np.ones_like(X_true) * 0.5
        M = np.array([[1, 0], [1, 0]])

        result = compute_coverage(X_true, X_pred, X_var, 0.95, M)
        assert 0.0 <= result <= 1.0


class TestCalibration:
    """Unit tests for calibration calculation."""

    def test_calibration_returns_two_arrays(self):
        """Verify calibration returns two arrays."""
        X_true = np.array([[1.0, 2.0, 3.0]])
        X_pred = np.array([[1.1, 2.2, 2.9]])
        X_var = np.array([[0.5, 0.5, 0.5]])
        M = np.ones_like(X_true)

        conf_levels, emp_coverage = compute_calibration(X_true, X_pred, X_var, M)
        assert isinstance(conf_levels, np.ndarray)
        assert isinstance(emp_coverage, np.ndarray)

    def test_calibration_arrays_same_length(self):
        """Verify calibration arrays have same length."""
        X_true = np.random.randn(20, 15)
        X_pred = np.random.randn(20, 15)
        X_var = np.abs(np.random.randn(20, 15))
        M = np.ones_like(X_true)

        conf_levels, emp_coverage = compute_calibration(X_true, X_pred, X_var, M)
        assert len(conf_levels) == len(emp_coverage)

    def test_calibration_coverage_in_valid_range(self):
        """Verify calibration coverage values are in [0, 1]."""
        X_true = np.random.randn(20, 15)
        X_pred = np.random.randn(20, 15)
        X_var = np.abs(np.random.randn(20, 15))
        M = np.ones_like(X_true)

        conf_levels, emp_coverage = compute_calibration(X_true, X_pred, X_var, M)
        assert np.all(emp_coverage >= 0.0)
        assert np.all(emp_coverage <= 1.0)


class TestRankCorrelation:
    """Unit tests for rank correlation calculation."""

    def test_rank_correlation_returns_float(self):
        """Verify rank correlation returns a float."""
        X_true = np.array([[1.0, 2.0, 3.0]])
        X_pred = np.array([[1.1, 2.2, 2.9]])
        M = np.ones_like(X_true)

        result = compute_rank_correlation(X_true, X_pred, M)
        assert isinstance(result, (float, np.floating))

    def test_rank_correlation_in_valid_range(self):
        """Verify rank correlation is in [-1, 1]."""
        X_true = np.random.randn(20, 15)
        X_pred = np.random.randn(20, 15)
        M = np.ones_like(X_true)

        result = compute_rank_correlation(X_true, X_pred, M)
        assert -1.0 <= result <= 1.0

    def test_rank_correlation_perfect_is_one(self):
        """Verify perfect correlation gives 1.0."""
        X_true = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        X_pred = X_true.copy()
        M = np.ones_like(X_true)

        result = compute_rank_correlation(X_true, X_pred, M)
        assert np.isclose(result, 1.0)


class TestComputeAllMetrics:
    """Unit tests for compute_all_metrics function."""

    def test_all_metrics_returns_dict(self):
        """Verify compute_all_metrics returns a dictionary."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        M = np.ones_like(X_true)

        result = compute_all_metrics(X_true, X_pred, M=M)
        assert isinstance(result, dict)

    def test_all_metrics_without_variance_has_basic_metrics(self):
        """Verify basic metrics are present without variance."""
        X_true = np.array([[1.0, 2.0, 3.0]])
        X_pred = np.array([[1.1, 2.2, 2.9]])
        M = np.ones_like(X_true)

        result = compute_all_metrics(X_true, X_pred, X_var=None, M=M)

        assert "rmse" in result
        assert "mae" in result
        assert "mape" in result
        assert "wmape" in result
        assert "rank_correlation" in result

    def test_all_metrics_without_variance_excludes_uncertainty(self):
        """Verify uncertainty metrics are excluded without variance."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        M = np.ones_like(X_true)

        result = compute_all_metrics(X_true, X_pred, X_var=None, M=M)

        assert "nll" not in result
        assert "coverage_95" not in result
        assert "coverage_90" not in result

    def test_all_metrics_with_variance_has_uncertainty_metrics(self):
        """Verify uncertainty metrics are present with variance."""
        X_true = np.array([[1.0, 2.0, 3.0]])
        X_pred = np.array([[1.1, 2.2, 2.9]])
        X_var = np.array([[0.5, 0.5, 0.5]])
        M = np.ones_like(X_true)

        result = compute_all_metrics(X_true, X_pred, X_var=X_var, M=M)

        assert "nll" in result
        assert "coverage_95" in result
        assert "coverage_90" in result
        assert "calibration" in result

    def test_all_metrics_all_values_finite(self):
        """Verify all metric values are finite for normal inputs."""
        X_true = np.random.randn(20, 15) + 10  # Positive values
        X_pred = X_true + np.random.randn(20, 15) * 0.1  # Small noise
        X_var = np.ones_like(X_true) * 0.5
        M = np.ones_like(X_true)

        result = compute_all_metrics(X_true, X_pred, X_var=X_var, M=M)

        # Check all scalar metrics are finite
        for key, value in result.items():
            if isinstance(value, (int, float, np.number)):
                assert np.isfinite(value), f"{key} is not finite"


class TestEdgeCases:
    """Unit tests for edge cases."""

    def test_empty_mask_returns_inf(self):
        """Verify empty mask returns inf."""
        X_true = np.array([[1.0, 2.0]])
        X_pred = np.array([[1.5, 2.5]])
        M = np.zeros_like(X_true)  # No observed entries

        rmse = compute_rmse(X_true, X_pred, M)
        mae = compute_mae(X_true, X_pred, M)
        wmape = compute_wmape(X_true, X_pred, M)

        assert rmse == np.inf
        assert mae == np.inf
        assert wmape == np.inf

    def test_single_value(self):
        """Verify metrics work with single value."""
        X_true = np.array([[5.0]])
        X_pred = np.array([[4.5]])
        M = np.ones_like(X_true)

        rmse = compute_rmse(X_true, X_pred, M)
        mae = compute_mae(X_true, X_pred, M)
        wmape = compute_wmape(X_true, X_pred, M)

        assert rmse == 0.5
        assert mae == 0.5
        assert wmape == 10.0  # 0.5/5.0 * 100

    def test_all_metrics_with_none_mask(self):
        """Verify metrics work when M=None (use all entries)."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.5, 2.5], [3.5, 4.5]])

        rmse = compute_rmse(X_true, X_pred, M=None)
        mae = compute_mae(X_true, X_pred, M=None)
        wmape = compute_wmape(X_true, X_pred, M=None)

        assert isinstance(rmse, (float, np.floating))
        assert isinstance(mae, (float, np.floating))
        assert isinstance(wmape, (float, np.floating))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
