"""
Tests for probmc.core.utils module.
"""

import numpy as np
import pytest

from probmc.core.utils import (
    check_compatibility,
    denormalize_matrix,
    initialize_latent_factors,
    normalize_matrix,
    validate_inputs,
    validate_matrix,
)


class TestNormalization:
    """Tests for matrix normalization functions."""

    def test_standard_normalization(self, small_matrix):
        """Test standard (z-score) normalization."""
        X_norm, params = normalize_matrix(small_matrix, method="standard")

        # Check that normalized matrix has mean ~0 and std ~1
        assert np.abs(np.nanmean(X_norm)) < 1e-6
        assert np.abs(np.nanstd(X_norm) - 1.0) < 1e-6

        # Check parameters
        assert "mean" in params
        assert "std" in params
        assert params["method"] == "standard"

        # Check denormalization recovers original
        X_recovered = denormalize_matrix(X_norm, params)
        np.testing.assert_allclose(X_recovered, small_matrix, rtol=1e-6)

    def test_minmax_normalization(self, small_matrix):
        """Test min-max normalization."""
        X_norm, params = normalize_matrix(small_matrix, method="minmax")

        # Check that normalized matrix is in [0, 1]
        assert np.nanmin(X_norm) >= -1e-6
        assert np.nanmax(X_norm) <= 1.0 + 1e-6

        # Check parameters
        assert "min" in params
        assert "max" in params
        assert params["method"] == "minmax"

        # Check denormalization recovers original
        X_recovered = denormalize_matrix(X_norm, params)
        np.testing.assert_allclose(X_recovered, small_matrix, rtol=1e-6)

    def test_robust_normalization(self, small_matrix):
        """Test robust (median-based) normalization."""
        X_norm, params = normalize_matrix(small_matrix, method="robust")

        # Check parameters
        assert "median" in params
        assert "mad" in params
        assert params["method"] == "robust"

        # Check denormalization recovers original
        X_recovered = denormalize_matrix(X_norm, params)
        np.testing.assert_allclose(X_recovered, small_matrix, rtol=1e-6)

    def test_normalization_with_nans(self, masked_small_matrix):
        """Test normalization handles NaN values correctly."""
        X_norm, params = normalize_matrix(masked_small_matrix, method="standard")

        # Check that NaNs are preserved
        assert np.sum(np.isnan(X_norm)) == np.sum(np.isnan(masked_small_matrix))
        assert np.isnan(X_norm).all() == np.isnan(masked_small_matrix).all()

    def test_invalid_normalization_method(self, small_matrix):
        """Test that invalid normalization method raises error."""
        with pytest.raises(ValueError, match="Unknown normalization method"):
            normalize_matrix(small_matrix, method="invalid")

    def test_invalid_denormalization_method(self, small_matrix):
        """Test that invalid denormalization method raises error."""
        params = {"method": "invalid"}
        with pytest.raises(ValueError, match="Unknown normalization method"):
            denormalize_matrix(small_matrix, params)


class TestValidation:
    """Tests for input validation functions."""

    def test_validate_matrix_valid(self, small_matrix):
        """Test validation of valid matrix."""
        validate_matrix(small_matrix)  # Should not raise

    def test_validate_matrix_empty(self):
        """Test validation rejects empty matrix."""
        X = np.array([])
        with pytest.raises(ValueError, match="Matrix cannot be empty"):
            validate_matrix(X)

    def test_validate_matrix_1d(self):
        """Test validation rejects 1D array."""
        X = np.array([1, 2, 3])
        with pytest.raises(ValueError, match="Matrix must be 2-dimensional"):
            validate_matrix(X)

    def test_validate_matrix_3d(self):
        """Test validation rejects 3D array."""
        X = np.ones((3, 3, 3))
        with pytest.raises(ValueError, match="Matrix must be 2-dimensional"):
            validate_matrix(X)

    def test_validate_inputs_valid(self, small_matrix, mcar_mask):
        """Test validation of valid inputs."""
        validate_inputs(small_matrix, mcar_mask)  # Should not raise

    def test_validate_inputs_shape_mismatch(self, small_matrix):
        """Test validation rejects shape mismatch."""
        M = np.ones((5, 5))  # Wrong shape
        with pytest.raises(ValueError, match="Shape mismatch"):
            validate_inputs(small_matrix, M)

    def test_check_compatibility_valid(self, small_matrix, mcar_mask):
        """Test compatibility check for valid inputs."""
        check_compatibility(small_matrix, mcar_mask)  # Should not raise

    def test_check_compatibility_shape_mismatch(self, small_matrix):
        """Test compatibility check rejects shape mismatch."""
        M = np.ones((5, 5))
        with pytest.raises(ValueError, match="Shape mismatch"):
            check_compatibility(small_matrix, M)

    def test_check_compatibility_empty(self):
        """Test compatibility check rejects empty inputs."""
        X = np.array([[]])
        M = np.array([[]])
        with pytest.raises(ValueError, match="Matrix and mask cannot be empty"):
            check_compatibility(X, M)


class TestLatentFactorInitialization:
    """Tests for latent factor initialization."""

    def test_initialize_basic(self, small_matrix, mcar_mask, random_state):
        """Test basic latent factor initialization."""
        rank = 3
        U, V = initialize_latent_factors(small_matrix, mcar_mask, rank, random_state)

        # Check shapes
        assert U.shape == (small_matrix.shape[0], rank)
        assert V.shape == (small_matrix.shape[1], rank)

        # Check that values are reasonable (not too large)
        assert np.abs(U).max() < 10.0
        assert np.abs(V).max() < 10.0

    def test_initialize_reproducible(self, small_matrix, mcar_mask, random_state):
        """Test that initialization is reproducible with same random_state."""
        rank = 3
        U1, V1 = initialize_latent_factors(small_matrix, mcar_mask, rank, random_state)
        U2, V2 = initialize_latent_factors(small_matrix, mcar_mask, rank, random_state)

        np.testing.assert_allclose(U1, U2)
        np.testing.assert_allclose(V1, V2)

    def test_initialize_different_ranks(self, small_matrix, mcar_mask, random_state):
        """Test initialization with different ranks."""
        for rank in [2, 5, 7]:
            U, V = initialize_latent_factors(
                small_matrix, mcar_mask, rank, random_state
            )
            assert U.shape == (small_matrix.shape[0], rank)
            assert V.shape == (small_matrix.shape[1], rank)

    def test_initialize_invalid_inputs(self, random_state):
        """Test initialization with invalid inputs."""
        X = np.ones((10, 8))
        M = np.ones((5, 5))  # Wrong shape

        with pytest.raises(ValueError):
            initialize_latent_factors(X, M, rank=3, random_state=random_state)

    def test_initialize_with_few_observations(self, random_state):
        """Test initialization with very few observations."""
        X = np.random.randn(10, 8)
        M = np.zeros((10, 8))
        M[0, 0] = 1  # Only one observed entry

        rank = 3
        U, V = initialize_latent_factors(X, M, rank, random_state)

        # Should fallback to random initialization
        assert U.shape == (10, rank)
        assert V.shape == (8, rank)

    def test_initialize_approximates_low_rank(self, random_state):
        """Test that SVD initialization approximates low-rank structure."""
        # Create a true low-rank matrix
        np.random.seed(random_state)
        n_rows, n_cols, true_rank = 20, 15, 3
        U_true = np.random.randn(n_rows, true_rank)
        V_true = np.random.randn(true_rank, n_cols)
        X = U_true @ V_true

        # Create mask with most entries observed
        M = np.random.rand(n_rows, n_cols) > 0.1

        # Initialize factors
        U, V = initialize_latent_factors(
            X, M, rank=true_rank, random_state=random_state
        )

        # Reconstruction should approximate the original matrix
        X_approx = U @ V.T
        reconstruction_error = np.linalg.norm(X - X_approx) / np.linalg.norm(X)

        # Error should be reasonably small for well-observed low-rank matrix
        assert reconstruction_error < 0.5


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_normalization_constant_matrix(self):
        """Test normalization of constant matrix."""
        X = np.ones((5, 5)) * 3.0

        # Standard normalization should handle zero std
        X_norm, params = normalize_matrix(X, method="standard")
        assert np.isfinite(X_norm).all()

        # MinMax should handle constant values
        X_norm, params = normalize_matrix(X, method="minmax")
        assert np.isfinite(X_norm).all()

    def test_normalization_single_row(self):
        """Test normalization of single row matrix."""
        X = np.array([[1.0, 2.0, 3.0, 4.0]])

        X_norm, params = normalize_matrix(X, method="standard")
        assert X_norm.shape == X.shape

        X_recovered = denormalize_matrix(X_norm, params)
        np.testing.assert_allclose(X_recovered, X)

    def test_normalization_single_column(self):
        """Test normalization of single column matrix."""
        X = np.array([[1.0], [2.0], [3.0], [4.0]])

        X_norm, params = normalize_matrix(X, method="standard")
        assert X_norm.shape == X.shape

        X_recovered = denormalize_matrix(X_norm, params)
        np.testing.assert_allclose(X_recovered, X)

    def test_initialize_rank_larger_than_dimensions(self, small_matrix, mcar_mask):
        """Test initialization when rank > min(n_rows, n_cols)."""
        rank = min(small_matrix.shape) + 5  # Larger than possible

        # Should still work but effective rank will be limited
        U, V = initialize_latent_factors(small_matrix, mcar_mask, rank, random_state=42)
        assert U.shape == (small_matrix.shape[0], rank)
        assert V.shape == (small_matrix.shape[1], rank)
