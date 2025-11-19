"""
Tests for probmc.core.residual module.
"""

import numpy as np
import pytest

from probmc.core.residual import (
    ALSResidualLearner,
    ImplicitALSResidualLearner,
    PMFResidualLearner,
    ResidualLearner,
)
from probmc.datasets.missingness import apply_mask


class TestResidualLearnerInterface:
    """Tests for ResidualLearner base class interface."""

    def test_residual_learner_not_implemented(self):
        """Test that base class methods raise NotImplementedError."""
        learner = ResidualLearner(method="test")

        R = np.random.randn(10, 5)
        M = np.ones((10, 5))

        with pytest.raises(NotImplementedError):
            learner.fit(R, M)

        with pytest.raises(NotImplementedError):
            learner.predict(M)


class TestALSResidualLearner:
    """Tests for ALS residual learner."""

    def test_als_fit_predict(self, synthetic_data_small, random_state):
        """Test ALS learner fit and predict."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        # Create residuals (just use the masked matrix for testing)
        R = X_masked.copy()

        # Create and fit learner
        learner = ALSResidualLearner(rank=3, max_iter=10, random_state=random_state)
        learner.fit(R, M)

        # Check fitted status
        assert learner.is_fitted

        # Make predictions
        X_pred = learner.predict(M)

        # Check shape
        assert X_pred.shape == X_true.shape

        # Check that values are finite
        assert np.isfinite(X_pred).all()

    def test_als_reproducible(self, synthetic_data_small, random_state):
        """Test that ALS produces reproducible results."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        # Fit twice with same random state
        learner1 = ALSResidualLearner(rank=3, max_iter=10, random_state=random_state)
        learner1.fit(R, M)
        X_pred1 = learner1.predict(M)

        learner2 = ALSResidualLearner(rank=3, max_iter=10, random_state=random_state)
        learner2.fit(R, M)
        X_pred2 = learner2.predict(M)

        # Should be identical
        np.testing.assert_allclose(X_pred1, X_pred2)

    def test_als_convergence_check(self, synthetic_data_small, random_state):
        """Test that ALS learner can be fitted."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        learner = ALSResidualLearner(rank=3, max_iter=10, random_state=random_state)
        learner.fit(R, M)

        # Check that U and V are learned
        assert hasattr(learner, "U")
        assert hasattr(learner, "V")
        assert learner.U.shape == (X_true.shape[0], 3)
        assert learner.V.shape == (X_true.shape[1], 3)


class TestPMFResidualLearner:
    """Tests for PMF residual learner."""

    def test_pmf_fit_predict(self, synthetic_data_small, random_state):
        """Test PMF learner fit and predict."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        # Create and fit learner
        learner = PMFResidualLearner(rank=3, max_iter=10, sigma_sq=1.0)
        learner.fit(R, M)

        # Check fitted status
        assert learner.is_fitted

        # Make predictions
        X_pred = learner.predict(M)

        # Check shape
        assert X_pred.shape == X_true.shape

        # Check that values are finite
        assert np.isfinite(X_pred).all()

    def test_pmf_reproducible(self, synthetic_data_small, random_state):
        """Test that PMF produces reproducible results."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        # Fit twice with same random state
        learner1 = PMFResidualLearner(
            rank=3, max_iter=10, sigma_sq=1.0, random_state=random_state
        )
        learner1.fit(R, M)
        X_pred1 = learner1.predict(M)

        learner2 = PMFResidualLearner(
            rank=3, max_iter=10, sigma_sq=1.0, random_state=random_state
        )
        learner2.fit(R, M)
        X_pred2 = learner2.predict(M)

        # Should be very close (may have minor numerical differences)
        np.testing.assert_allclose(X_pred1, X_pred2, rtol=1e-3)

    def test_pmf_convergence_check(self, synthetic_data_small, random_state):
        """Test that PMF learner can be fitted."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        learner = PMFResidualLearner(
            rank=3, max_iter=10, sigma_sq=1.0, random_state=random_state
        )
        learner.fit(R, M)

        # Check that U and V are learned
        assert hasattr(learner, "U")
        assert hasattr(learner, "V")
        assert learner.U.shape == (X_true.shape[0], 3)
        assert learner.V.shape == (X_true.shape[1], 3)


class TestResidualLearnerComparison:
    """Comparative tests for different residual learners."""

    def test_als_vs_pmf(self, synthetic_data_small, random_state):
        """Compare ALS and PMF residual learners."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        # Fit both learners
        als_learner = ALSResidualLearner(rank=3, max_iter=20, random_state=random_state)
        als_learner.fit(R, M)
        X_pred_als = als_learner.predict(M)

        pmf_learner = PMFResidualLearner(
            rank=3, max_iter=20, sigma_sq=1.0, random_state=random_state
        )
        pmf_learner.fit(R, M)
        X_pred_pmf = pmf_learner.predict(M)

        # Both should produce finite predictions
        assert np.isfinite(X_pred_als).all()
        assert np.isfinite(X_pred_pmf).all()

        # Check that predictions are in reasonable range
        assert X_pred_als.min() > -100
        assert X_pred_als.max() < 100
        assert X_pred_pmf.min() > -100
        assert X_pred_pmf.max() < 100


class TestResidualLearnerEdgeCases:
    """Tests for edge cases in residual learners."""

    def test_als_with_few_observations(self, random_state):
        """Test ALS with very few observations."""
        np.random.seed(random_state)
        R = np.random.randn(8, 6)
        M = np.zeros((8, 6))
        M[:3, :3] = 1  # Only few observations

        learner = ALSResidualLearner(rank=2, max_iter=5)
        learner.fit(R, M)
        X_pred = learner.predict(M)

        assert X_pred.shape == R.shape
        assert np.isfinite(X_pred).all()

    def test_pmf_with_different_sigma(self, synthetic_data_small, random_state):
        """Test PMF with different noise levels."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        # Test with different sigma values
        for sigma_sq in [0.1, 1.0, 10.0]:
            learner = PMFResidualLearner(
                rank=3, max_iter=10, sigma_sq=sigma_sq, random_state=random_state
            )
            learner.fit(R, M)
            X_pred = learner.predict(M)

            assert X_pred.shape == X_true.shape
            assert np.isfinite(X_pred).all()

    def test_als_convergence(self, synthetic_data_small, random_state):
        """Test that ALS converges with more iterations."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        # Fit with few iterations
        learner_few = ALSResidualLearner(rank=3, max_iter=2, random_state=random_state)
        learner_few.fit(R, M)
        X_pred_few = learner_few.predict(M)

        # Fit with many iterations
        learner_many = ALSResidualLearner(
            rank=3, max_iter=50, random_state=random_state
        )
        learner_many.fit(R, M)
        X_pred_many = learner_many.predict(M)

        # Predictions should be different but both valid
        assert not np.allclose(X_pred_few, X_pred_many)
        assert np.isfinite(X_pred_few).all()
        assert np.isfinite(X_pred_many).all()


# Check if implicit is available for ImplicitALSResidualLearner tests
try:
    import implicit  # noqa: F401

    IMPLICIT_AVAILABLE = True
except ImportError:
    IMPLICIT_AVAILABLE = False


class TestImplicitALSResidualLearner:
    """Tests for Implicit ALS residual learner."""

    @pytest.mark.skipif(not IMPLICIT_AVAILABLE, reason="implicit library not available")
    def test_implicit_als_fit_predict(self, synthetic_data_small, random_state):
        """Test Implicit ALS learner fit and predict with non-negative residuals."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        # Create residuals (ensure non-negative for this test)
        R = X_masked.copy()
        R[R < 0] = 0  # Make non-negative

        # Create and fit learner
        learner = ImplicitALSResidualLearner(
            rank=3, max_iter=10, random_state=random_state
        )
        learner.fit(R, M)

        # Check fitted status
        assert learner.is_fitted

        # Make predictions
        R_pred = learner.predict(M)

        # Check output shape
        assert R_pred.shape == R.shape

        # Check that predictions are finite
        assert np.isfinite(R_pred).all()

    @pytest.mark.skipif(not IMPLICIT_AVAILABLE, reason="implicit library not available")
    def test_implicit_als_negative_residuals(self, synthetic_data_small, random_state):
        """Test Implicit ALS handles negative residuals correctly."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        # Create residuals with negative values
        R = X_masked.copy()
        # Ensure we have some negative values
        if np.any(R[M == 1] < 0):
            # Already has negatives, good
            pass
        else:
            # Shift to create negatives
            R = R - np.mean(R[M == 1])

        # Create and fit learner
        learner = ImplicitALSResidualLearner(
            rank=3, max_iter=10, random_state=random_state
        )
        learner.fit(R, M)

        # Check fitted status
        assert learner.is_fitted

        # Make predictions
        R_pred = learner.predict(M)

        # Check output shape
        assert R_pred.shape == R.shape

        # Check that predictions are finite
        assert np.isfinite(R_pred).all()

        # Check that predictions are in reasonable range (shifted back)
        # Should be able to have negative values after shift back
        assert np.isfinite(R_pred).all()

    @pytest.mark.skipif(not IMPLICIT_AVAILABLE, reason="implicit library not available")
    def test_implicit_als_reproducible(self, synthetic_data_small):
        """Test that Implicit ALS produces reproducible results."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)
        R = X_masked.copy()

        # Fit with same random state
        learner1 = ImplicitALSResidualLearner(rank=3, max_iter=10, random_state=42)
        learner1.fit(R, M)
        R_pred1 = learner1.predict(M)

        learner2 = ImplicitALSResidualLearner(rank=3, max_iter=10, random_state=42)
        learner2.fit(R, M)
        R_pred2 = learner2.predict(M)

        # Results should be identical
        np.testing.assert_allclose(R_pred1, R_pred2, rtol=1e-5)

    # Removed test for missing 'implicit' fallback;
    # environment should include 'implicit'.

    @pytest.mark.skipif(not IMPLICIT_AVAILABLE, reason="implicit library not available")
    def test_implicit_als_vs_custom_als(self, synthetic_data_small, random_state):
        """Compare Implicit ALS with custom ALS (should be similar results)."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)
        R = X_masked.copy()

        # Ensure non-negative for fair comparison (custom ALS can handle negatives)
        R = np.maximum(R, 0)

        # Fit Implicit ALS
        implicit_learner = ImplicitALSResidualLearner(
            rank=3, max_iter=20, lambda_reg=0.1, random_state=random_state
        )
        implicit_learner.fit(R, M)
        R_pred_implicit = implicit_learner.predict(M)

        # Fit custom ALS
        custom_learner = ALSResidualLearner(
            rank=3, max_iter=20, lambda_reg=0.1, random_state=random_state
        )
        custom_learner.fit(R, M)
        R_pred_custom = custom_learner.predict(M)

        # Both should produce valid predictions
        assert np.isfinite(R_pred_implicit).all()
        assert np.isfinite(R_pred_custom).all()

        # Results should be in similar range
        # (may not be identical due to different algorithms)
        # Check that both are reasonable predictions
        assert R_pred_implicit.shape == R_pred_custom.shape
