"""
Tests for probmc.core.structured module.
"""

import numpy as np
import pytest

from probmc.core.structured import LinearStructuredLearner, StructureLearner
from probmc.datasets.missingness import apply_mask


class TestStructureLearnerInterface:
    """Tests for StructureLearner base class interface."""

    def test_structure_learner_not_implemented(self):
        """Test that base class methods raise NotImplementedError."""
        learner = StructureLearner(method="test")

        U = np.random.randn(10, 3)
        V = np.random.randn(5, 3)
        X = np.random.randn(10, 5)
        M = np.ones((10, 5))

        with pytest.raises(NotImplementedError):
            learner.fit(X, M, U, V)

        with pytest.raises(NotImplementedError):
            learner.predict(U, V)

        with pytest.raises(NotImplementedError):
            learner.get_feature_importance()


class TestLinearStructuredLearner:
    """Tests for LinearStructuredLearner."""

    def test_linear_fit_predict(self, synthetic_data_small, random_state):
        """Test linear learner fit and predict."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        # Initialize latent factors
        from probmc.core.utils import initialize_latent_factors

        U, V = initialize_latent_factors(X_masked, M, rank=3, random_state=random_state)

        # Create and fit learner
        learner = LinearStructuredLearner()
        learner.fit(X_masked, M, U, V)

        # Check fitted status
        assert learner.is_fitted

        # Make predictions
        X_pred = learner.predict(U, V)

        # Check shape
        assert X_pred.shape == X_true.shape

        # Check prediction quality (should be reasonable)
        mask_obs = M == 1
        rmse = np.sqrt(np.mean((X_true[mask_obs] - X_pred[mask_obs]) ** 2))
        assert rmse < 2.0  # Reasonable threshold for noisy synthetic data

    def test_linear_reproducible(self, synthetic_data_small, random_state):
        """Test that linear learner produces reproducible results."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        from probmc.core.utils import initialize_latent_factors

        U, V = initialize_latent_factors(X_masked, M, rank=3, random_state=random_state)

        # Fit twice
        learner1 = LinearStructuredLearner()
        learner1.fit(X_masked, M, U, V)
        X_pred1 = learner1.predict(U, V)

        learner2 = LinearStructuredLearner()
        learner2.fit(X_masked, M, U, V)
        X_pred2 = learner2.predict(U, V)

        # Should be identical
        np.testing.assert_allclose(X_pred1, X_pred2)

    def test_linear_get_feature_importance(self, synthetic_data_small, random_state):
        """Test that linear learner returns None for feature importance."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        from probmc.core.utils import initialize_latent_factors

        U, V = initialize_latent_factors(X_masked, M, rank=3, random_state=random_state)

        learner = LinearStructuredLearner()
        learner.fit(X_masked, M, U, V)

        # Linear regression provides coefficients as feature importance
        importance = learner.get_feature_importance()
        assert importance is not None
        assert len(importance) == 2 * U.shape[1]  # Concatenated U and V features


class TestLinearStructuredLearnerInstantiation:
    """Tests for LinearStructuredLearner instantiation."""

    def test_create_linear(self):
        """Test creating linear learner."""
        learner = LinearStructuredLearner()
        assert isinstance(learner, LinearStructuredLearner)
        assert learner.method == "linear"

    def test_create_with_params(self):
        """Test creating learner with parameters."""
        # Linear doesn't use extra params, but should accept them
        learner = LinearStructuredLearner(param1=1, param2=2)
        assert isinstance(learner, LinearStructuredLearner)
        assert learner.params["param1"] == 1
        assert learner.params["param2"] == 2

    @pytest.mark.parametrize(
        "method_class",
        [
            "LightGBMStructuredLearner",
            "XGBoostStructuredLearner",
            "RandomForestStructuredLearner",
        ],
    )
    def test_create_tree_based_methods(self, method_class):
        """Test creating tree-based learners."""
        try:
            from probmc.core import structured

            learner_cls = getattr(structured, method_class)
            learner = learner_cls()
            assert learner.method in ["lightgbm", "xgboost", "rf"]
        except ImportError:
            pytest.skip(f"{method_class} dependencies not installed")


class TestStructuredLearnerEdgeCases:
    """Tests for edge cases in structured learners."""

    def test_linear_with_few_observations(self, random_state):
        """Test linear learner with very few observations."""
        np.random.seed(random_state)
        X = np.random.randn(5, 4)
        M = np.ones((5, 4))
        M[3:, 2:] = 0  # Only ~10 observations

        U = np.random.randn(5, 2)
        V = np.random.randn(4, 2)

        learner = LinearStructuredLearner()
        learner.fit(X, M, U, V)
        X_pred = learner.predict(U, V)

        assert X_pred.shape == X.shape
        assert np.isfinite(X_pred).all()

    def test_linear_with_single_observation(self, random_state):
        """Test linear learner with only one observation."""
        np.random.seed(random_state)
        X = np.random.randn(3, 3)
        M = np.zeros((3, 3))
        M[0, 0] = 1  # Only one observation

        U = np.random.randn(3, 2)
        V = np.random.randn(3, 2)

        learner = LinearStructuredLearner()
        learner.fit(X, M, U, V)
        X_pred = learner.predict(U, V)

        assert X_pred.shape == X.shape
        assert np.isfinite(X_pred).all()

    def test_linear_high_dimensional(self, random_state):
        """Test linear learner with high-dimensional latent factors."""
        np.random.seed(random_state)
        X = np.random.randn(15, 12)
        M = np.random.rand(15, 12) > 0.3

        rank = 8  # High rank
        U = np.random.randn(15, rank)
        V = np.random.randn(12, rank)

        learner = LinearStructuredLearner()
        learner.fit(X, M, U, V)
        X_pred = learner.predict(U, V)

        assert X_pred.shape == X.shape
        assert np.isfinite(X_pred).all()


class TestStructuredLearnerIntegration:
    """Integration tests for structured learners."""

    def test_linear_low_rank_recovery(self, random_state):
        """Test that linear learner can recover low-rank structure."""
        np.random.seed(random_state)

        # Create true low-rank structure
        n_rows, n_cols, rank = 30, 20, 3
        U_true = np.random.randn(n_rows, rank) * 0.5
        V_true = np.random.randn(n_cols, rank) * 0.5
        X_true = U_true @ V_true.T

        # Add small noise
        X_noisy = X_true + np.random.randn(n_rows, n_cols) * 0.1

        # Create mask
        M = np.random.rand(n_rows, n_cols) > 0.3

        # Fit learner with true factors
        learner = LinearStructuredLearner()
        learner.fit(X_noisy, M, U_true, V_true)
        X_pred = learner.predict(U_true, V_true)

        # Should recover structure well
        reconstruction_error = np.sqrt(np.mean((X_true - X_pred) ** 2))
        assert reconstruction_error < 0.5

    def test_linear_captures_nonlinearity(self, random_state):
        """Test linear learner's ability to capture patterns."""
        np.random.seed(random_state)

        # Create data with some structure
        n_rows, n_cols, rank = 25, 15, 4
        U = np.random.randn(n_rows, rank)
        V = np.random.randn(n_cols, rank)

        # Linear combination
        X = U @ V.T + np.random.randn(n_rows, n_cols) * 0.2

        # Create mask
        M = np.random.rand(n_rows, n_cols) > 0.2

        # Fit and predict
        learner = LinearStructuredLearner()
        learner.fit(X, M, U, V)
        X_pred = learner.predict(U, V)

        # Check that predictions are reasonable on observed entries
        mask_obs = M == 1
        mae = np.mean(np.abs(X[mask_obs] - X_pred[mask_obs]))
        assert mae < 2.0  # Reasonable threshold given noise and randomness
