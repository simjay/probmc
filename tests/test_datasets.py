"""
Tests for dataset loading functionality.
"""

import numpy as np
import pytest

from probmc.benchmarks.benchmark import Benchmark

# Valid mask dtypes across all datasets
VALID_MASK_DTYPES = [np.int8, np.int64, np.float64]


class TestLoadDataset:
    """Tests for dataset loading."""

    def test_load_movielens_dataset(self):
        """Test loading MovieLens dataset."""
        config = {
            "type": "movielens",
            "name": "100k",
        }

        try:
            X, M = Benchmark.load_dataset(config)

            # Check that we got valid data
            assert X.shape == M.shape
            assert X.shape[0] > 0  # Has users
            assert X.shape[1] > 0  # Has movies
            assert M.dtype in VALID_MASK_DTYPES
            # Check that some entries are observed (ratings exist)
            assert M.sum() > 0
            # Check that some entries are missing (not all ratings exist)
            assert M.sum() < M.size
        except FileNotFoundError:
            pytest.skip("MovieLens dataset not found")

    def test_load_coat(self):
        """Test loading Coat dataset."""
        config = {"type": "coat"}

        try:
            X, M = Benchmark.load_dataset(config)

            # Check that we got valid data
            assert X.shape == M.shape
            assert X.shape[0] > 0  # Has users
            assert X.shape[1] > 0  # Has items
            assert M.dtype in VALID_MASK_DTYPES
            # Check that some entries are observed
            assert M.sum() > 0
            # Check that some entries are missing
            assert M.sum() < M.size
        except FileNotFoundError:
            pytest.skip("Coat dataset not found")

    def test_load_yahoo_r3(self):
        """Test loading Yahoo R3 dataset."""
        config = {"type": "yahoo_r3", "split": "combined"}

        try:
            X, M = Benchmark.load_dataset(config)

            # Check that we got valid data
            assert X.shape == M.shape
            assert X.shape[0] > 0  # Has users
            assert X.shape[1] > 0  # Has items
            assert M.dtype in VALID_MASK_DTYPES
            # Check that some entries are observed
            assert M.sum() > 0
            # Check that some entries are missing
            assert M.sum() < M.size
        except FileNotFoundError:
            pytest.skip("Yahoo R3 dataset not found")

    def test_unknown_dataset_type(self):
        """Test that unknown dataset type raises error."""
        config = {"type": "unknown"}

        with pytest.raises(ValueError, match="Unknown dataset type"):
            Benchmark.load_dataset(config)
