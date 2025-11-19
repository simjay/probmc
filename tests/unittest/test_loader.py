"""
Tests for probmc.core.loader module.
"""

import numpy as np
import pytest

from probmc.core.loader import load_dataset


class TestLoadDataset:
    """Tests for load_dataset function."""

    def test_load_synthetic_dataset(self):
        """Test loading synthetic dataset."""
        config = {
            "type": "synthetic",
            "n_rows": 20,
            "n_cols": 15,
            "rank": 3,
            "noise_level": 0.1,
            "missing_ratio": 0.3,
            "pattern": "mcar",
            "random_state": 42,
        }

        X, M = load_dataset(config)

        assert X.shape == (20, 15)
        assert M.shape == (20, 15)
        assert M.dtype in [np.int8, np.float64]
        # Check that some entries are missing
        assert M.sum() < M.size

    def test_load_synthetic_with_defaults(self):
        """Test loading synthetic dataset with minimal config."""
        config = {"type": "synthetic", "n_rows": 10, "n_cols": 8}

        X, M = load_dataset(config)

        assert X.shape == (10, 8)
        assert M.shape == (10, 8)

    def test_load_movielens_dataset(self):
        """Test loading MovieLens dataset."""
        pytest.skip("MovieLens dataset requires network download - skip in unit tests")

    def test_unknown_dataset_type(self):
        """Test that unknown dataset type raises error."""
        config = {"type": "unknown"}

        with pytest.raises(ValueError, match="Unknown dataset type"):
            load_dataset(config)


class TestLoaderIntegration:
    """Integration tests for loader functionality."""

    def test_synthetic_data_structure(self):
        """Test that synthetic data has expected structure."""
        config = {
            "type": "synthetic",
            "n_rows": 30,
            "n_cols": 20,
            "rank": 5,
            "missing_ratio": 0.4,
            "pattern": "mcar",
            "random_state": 42,
        }

        X, M = load_dataset(config)

        # Check shapes
        assert X.shape == (30, 20)
        assert M.shape == (30, 20)

        # Check that approximately 60% are observed
        observed_ratio = M.sum() / M.size
        assert 0.5 < observed_ratio < 0.7  # Allow some variance

        # Check that observed entries are not NaN
        observed_mask = M == 1
        observed_entries = X[observed_mask]
        assert not np.isnan(observed_entries).any()

        # Synthetic data generator doesn't set missing to NaN by default
        # Just check that we have the correct mask
        missing_mask = M == 0
        assert missing_mask.sum() > 0  # Some entries are missing

    def test_different_missingness_patterns(self):
        """Test loading with different missingness patterns."""
        for pattern in ["mcar", "mar", "mnar"]:
            config = {
                "type": "synthetic",
                "n_rows": 20,
                "n_cols": 15,
                "rank": 3,
                "missing_ratio": 0.3,
                "pattern": pattern,
                "random_state": 42,
            }

            X, M = load_dataset(config)

            assert X.shape == (20, 15)
            assert M.shape == (20, 15)
            # All patterns should produce some missing data
            assert M.sum() < M.size
