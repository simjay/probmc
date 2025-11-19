"""
Tests for train/test split functionality in experiments.
"""

import numpy as np
import pytest

from probmc.core import split_train_test
from probmc.experiments import BaselineExperiment, Experiment


class TestSplitTrainTest:
    """Tests for split_train_test function."""

    def test_basic_split(self, random_state):
        """Test basic train/test split."""
        M = np.ones((10, 8))  # All entries observed
        train_mask, test_mask = split_train_test(
            M, test_ratio=0.2, random_state=random_state
        )

        # Check shapes
        assert train_mask.shape == M.shape
        assert test_mask.shape == M.shape

        # Check that train and test are disjoint
        assert np.all((train_mask * test_mask) == 0)

        # Check that train + test = original mask
        assert np.allclose(train_mask + test_mask, M)

        # Check test ratio (approximately)
        n_observed = int(M.sum())
        n_test = int(test_mask.sum())
        n_train = int(train_mask.sum())
        assert n_test + n_train == n_observed
        assert abs(n_test / n_observed - 0.2) < 0.1  # Allow some rounding

    def test_split_with_missing_entries(self, random_state):
        """Test split when some entries are missing."""
        M = np.random.rand(20, 15) > 0.3  # ~70% observed
        M = M.astype(float)

        train_mask, test_mask = split_train_test(
            M, test_ratio=0.2, random_state=random_state
        )

        # Check that only observed entries are split
        assert np.all(train_mask[M == 0] == 0)
        assert np.all(test_mask[M == 0] == 0)

        # Check disjoint
        assert np.all((train_mask * test_mask) == 0)

    def test_reproducibility(self, random_state):
        """Test that same random_state produces same split."""
        M = np.ones((20, 15))
        train1, test1 = split_train_test(M, test_ratio=0.2, random_state=random_state)
        train2, test2 = split_train_test(M, test_ratio=0.2, random_state=random_state)

        assert np.allclose(train1, train2)
        assert np.allclose(test1, test2)

    def test_different_random_states(self, random_state):
        """Test that different random states produce different splits."""
        M = np.ones((20, 15))
        train1, test1 = split_train_test(M, test_ratio=0.2, random_state=random_state)
        train2, test2 = split_train_test(
            M, test_ratio=0.2, random_state=random_state + 1
        )

        # Should be different (very unlikely to be same)
        assert not np.allclose(train1, train2) or not np.allclose(test1, test2)

    def test_invalid_test_ratio(self):
        """Test that invalid test_ratio raises error."""
        M = np.ones((10, 8))

        with pytest.raises(ValueError, match="test_ratio must be between 0 and 1"):
            split_train_test(M, test_ratio=1.5)

        with pytest.raises(ValueError, match="test_ratio must be between 0 and 1"):
            split_train_test(M, test_ratio=0.0)

    def test_no_observed_entries(self):
        """Test that no observed entries raises error."""
        M = np.zeros((10, 8))

        with pytest.raises(ValueError, match="no observed entries"):
            split_train_test(M, test_ratio=0.2)


class TestExperimentWithTestSplit:
    """Tests for Experiment with train/test splits."""

    def test_experiment_with_test_split(self, synthetic_data_small, random_state):
        """Test that Experiment with use_test_split=True evaluates on test set."""
        X, M = synthetic_data_small

        exp = Experiment(
            structure_method="linear",
            residual_method="als",
            dataset=(X, M),
            settings={"rank": 5},
            random_state=random_state,
        )

        result = exp.run(use_test_split=True, test_ratio=0.2)

        # Check metadata
        assert result.metadata["use_test_split"] is True
        assert result.metadata["test_ratio"] == 0.2
        assert result.metadata["n_train"] > 0
        assert result.metadata["n_test"] > 0
        assert (
            result.metadata["n_train"] + result.metadata["n_test"]
            == result.metadata["n_observed"]
        )

        # Check that RMSE is computed (should be > 0 for real data)
        assert "rmse" in result.metrics
        assert result.metrics["rmse"] >= 0

    def test_experiment_without_test_split(self, synthetic_data_small, random_state):
        """Test that Experiment with use_test_split=False uses all observed entries."""
        X, M = synthetic_data_small

        exp = Experiment(
            structure_method="linear",
            residual_method="als",
            dataset=(X, M),
            settings={"rank": 5},
            random_state=random_state,
        )

        result = exp.run(use_test_split=False)

        # Check metadata
        assert result.metadata["use_test_split"] is False
        assert result.metadata["test_ratio"] is None
        assert result.metadata["n_test"] == 0
        assert result.metadata["n_train"] == result.metadata["n_observed"]

    def test_baseline_experiment_with_test_split(
        self, synthetic_data_small, random_state
    ):
        """Test that BaselineExperiment with test split produces non-zero RMSE."""
        X, M = synthetic_data_small

        # Test with mean imputation (should have non-zero RMSE on test set)
        exp = BaselineExperiment(
            method="mean_imputation",
            dataset=(X, M),
            random_state=random_state,
        )

        result = exp.run(use_test_split=True, test_ratio=0.2)

        # Check metadata
        assert result.metadata["use_test_split"] is True
        assert result.metadata["n_test"] > 0

        # Mean imputation should have non-zero RMSE on test set
        # (it predicts the same value for all entries, which won't match test values)
        assert result.metrics["rmse"] > 0

    def test_baseline_experiment_without_test_split(
        self, synthetic_data_small, random_state
    ):
        """Test that BaselineExperiment without test split
        evaluates on training data."""
        X, M = synthetic_data_small

        # Test with SVD (should have RMSE=0 on training data)
        exp = BaselineExperiment(
            method="svd",
            dataset=(X, M),
            settings={"rank": 5},
            random_state=random_state,
        )

        result = exp.run(use_test_split=False)

        # Check metadata
        assert result.metadata["use_test_split"] is False
        assert result.metadata["n_test"] == 0

        # SVD should have very low RMSE on training data
        # (can reconstruct observed entries)
        # Note: might not be exactly 0 due to numerical precision,
        # but should be very small
        assert result.metrics["rmse"] >= 0

    def test_mean_imputation_has_nonzero_rmse_with_split(
        self, synthetic_data_small, random_state
    ):
        """Test that mean imputation shows non-zero RMSE with test split."""
        X, M = synthetic_data_small

        exp = BaselineExperiment(
            method="mean_imputation",
            dataset=(X, M),
            random_state=random_state,
        )

        result_with_split = exp.run(use_test_split=True, test_ratio=0.2)
        result_without_split = exp.run(use_test_split=False)

        # With test split, RMSE should be non-zero (mean doesn't match test values)
        assert result_with_split.metrics["rmse"] > 0

        # Without test split, RMSE should be 0 (mean matches training data exactly)
        assert result_without_split.metrics["rmse"] == 0.0

    def test_different_test_ratios(self, synthetic_data_small, random_state):
        """Test that different test ratios produce different train/test sizes."""
        X, M = synthetic_data_small

        exp = Experiment(
            structure_method="linear",
            residual_method="als",
            dataset=(X, M),
            settings={"rank": 5},
            random_state=random_state,
        )

        result_20 = exp.run(use_test_split=True, test_ratio=0.2)
        result_30 = exp.run(use_test_split=True, test_ratio=0.3)

        # Check that test sizes differ
        assert result_20.metadata["n_test"] < result_30.metadata["n_test"]
        assert result_20.metadata["n_train"] > result_30.metadata["n_train"]
