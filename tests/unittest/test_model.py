"""
Tests for probmc.core.model module.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.datasets.missingness import apply_mask


class TestProbabilisticMatrixCompletionInit:
    """Tests for ProbabilisticMatrixCompletion initialization."""

    def test_default_initialization(self):
        """Test default initialization."""
        model = ProbabilisticMatrixCompletion()

        assert model.structure_method == "linear"
        assert model.residual_method == "als"
        assert model.rank == 10
        assert model.normalize is True
        assert not model.is_fitted

    def test_custom_initialization(self):
        """Test initialization with custom parameters."""
        model = ProbabilisticMatrixCompletion(
            structure_method="lightgbm",
            residual_method="pmf",
            rank=5,
            normalize=False,
            random_state=42,
        )

        assert model.structure_method == "lightgbm"
        assert model.residual_method == "pmf"
        assert model.rank == 5
        assert model.normalize is False
        assert model.random_state == 42

    def test_invalid_structure_method(self):
        """Test that invalid structure method raises error."""
        with pytest.raises(ValueError, match="Unknown method"):
            model = ProbabilisticMatrixCompletion(structure_method="invalid")
            # Trigger method creation
            X = np.random.randn(10, 8)
            M = np.ones((10, 8))
            model.fit(X, M)

    def test_invalid_residual_method(self):
        """Test that invalid residual method raises error."""
        with pytest.raises(ValueError, match="Unknown residual method"):
            model = ProbabilisticMatrixCompletion(residual_method="invalid")
            # Trigger method creation
            X = np.random.randn(10, 8)
            M = np.ones((10, 8))
            model.fit(X, M)


class TestProbabilisticMatrixCompletionFit:
    """Tests for ProbabilisticMatrixCompletion fit method."""

    def test_fit_basic(self, synthetic_data_small, random_state):
        """Test basic fit functionality."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="als",
            rank=3,
            random_state=random_state,
        )

        model.fit(X_masked, M)

        assert model.is_fitted
        assert hasattr(model, "U")
        assert hasattr(model, "V")
        assert model.U.shape == (X_true.shape[0], 3)
        assert model.V.shape == (X_true.shape[1], 3)

    def test_fit_with_normalization(self, synthetic_data_small, random_state):
        """Test fit with normalization enabled."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(normalize=True, random_state=random_state)

        model.fit(X_masked, M)

        assert model.is_fitted
        assert model.normalization_params is not None
        assert "mean" in model.normalization_params
        assert "std" in model.normalization_params

    def test_fit_without_normalization(self, synthetic_data_small, random_state):
        """Test fit without normalization."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            normalize=False, random_state=random_state
        )

        model.fit(X_masked, M)

        assert model.is_fitted
        assert model.normalization_params is None

    def test_fit_reproducible(self, synthetic_data_small, random_state):
        """Test that fit is reproducible with same random state."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model1 = ProbabilisticMatrixCompletion(rank=3, random_state=random_state)
        model1.fit(X_masked, M, fit_variance=True)
        X_pred1 = model1.predict(X_masked, M)

        model2 = ProbabilisticMatrixCompletion(rank=3, random_state=random_state)
        model2.fit(X_masked, M, fit_variance=True)
        X_pred2 = model2.predict(X_masked, M)

        np.testing.assert_allclose(X_pred1, X_pred2, rtol=1e-3)


class TestProbabilisticMatrixCompletionPredict:
    """Tests for ProbabilisticMatrixCompletion predict method."""

    def test_predict_basic(self, synthetic_data_small, random_state):
        """Test basic predict functionality."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(rank=3, random_state=random_state)
        model.fit(X_masked, M, fit_variance=True)

        X_pred = model.predict(X_masked, M)
        X_var = model.get_variance(M)

        assert X_pred.shape == X_true.shape
        assert X_var.shape == X_true.shape
        assert np.isfinite(X_pred).all()
        assert np.isfinite(X_var).all()
        assert (X_var >= 0).all()  # Variance should be non-negative

    def test_predict_before_fit(self, synthetic_data_small):
        """Test that predict before fit raises error."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion()

        with pytest.raises(ValueError, match="Model must be fitted"):
            model.predict(X_masked, M)

    def test_predict_quality(self, random_state):
        """Test that predictions are reasonable quality."""
        # Create low-rank data with noise
        np.random.seed(random_state)
        n_rows, n_cols, true_rank = 30, 20, 3
        U_true = np.random.randn(n_rows, true_rank) * 0.5
        V_true = np.random.randn(true_rank, n_cols) * 0.5
        X_true = U_true @ V_true + np.random.randn(n_rows, n_cols) * 0.1

        # Create mask
        M = np.random.rand(n_rows, n_cols) > 0.3
        X_masked = apply_mask(X_true, M)

        # Fit and predict
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="als",
            rank=true_rank,
            random_state=random_state,
        )
        model.fit(X_masked, M, fit_variance=True)
        X_pred = model.predict(X_masked, M)
        _ = model.get_variance(M)

        # Check prediction quality on missing entries
        missing_mask = M == 0
        rmse = np.sqrt(np.mean((X_true[missing_mask] - X_pred[missing_mask]) ** 2))

        # Should be better than random
        assert rmse < 2.0


class TestProbabilisticMatrixCompletionPersistence:
    """Tests for model save/load functionality."""

    def test_save_load(self, synthetic_data_small, random_state):
        """Test save and load functionality."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        # Fit model with variance
        model = ProbabilisticMatrixCompletion(rank=3, random_state=random_state)
        model.fit(X_masked, M, fit_variance=True)
        X_pred1 = model.predict(X_masked, M)
        X_var1 = model.get_variance(M)

        # Save model
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            model_path = f.name

        try:
            model.save(model_path)

            # Load model
            loaded_model = ProbabilisticMatrixCompletion.load(model_path)

            # Check loaded model
            assert loaded_model.is_fitted
            assert loaded_model.structure_method == model.structure_method
            assert loaded_model.residual_method == model.residual_method
            assert loaded_model.rank == model.rank

            # Check predictions are identical
            X_pred2 = loaded_model.predict(X_masked, M)
            X_var2 = loaded_model.get_variance(M)
            np.testing.assert_allclose(X_pred1, X_pred2)
            np.testing.assert_allclose(X_var1, X_var2)

        finally:
            # Clean up
            Path(model_path).unlink(missing_ok=True)

    def test_save_before_fit(self, synthetic_data_small):
        """Test that save before fit raises error."""
        model = ProbabilisticMatrixCompletion()

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            model_path = f.name

        try:
            with pytest.raises(ValueError, match="Model must be fitted before saving"):
                model.save(model_path)
        finally:
            Path(model_path).unlink(missing_ok=True)

    def test_load_nonexistent_file(self):
        """Test that loading nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            ProbabilisticMatrixCompletion.load("nonexistent_model.pkl")


class TestProbabilisticMatrixCompletionMethods:
    """Tests for different structure and residual method combinations."""

    @pytest.mark.parametrize("structure_method", ["linear"])
    @pytest.mark.parametrize("residual_method", ["als", "pmf"])
    def test_method_combinations(
        self, structure_method, residual_method, synthetic_data_small, random_state
    ):
        """Test different method combinations."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            structure_method=structure_method,
            residual_method=residual_method,
            rank=3,
            random_state=random_state,
        )

        model.fit(X_masked, M, fit_variance=True)
        X_pred = model.predict(X_masked, M)
        X_var = model.get_variance(M)

        assert X_pred.shape == X_true.shape
        assert X_var.shape == X_true.shape
        assert np.isfinite(X_pred).all()
        assert np.isfinite(X_var).all()


class TestProbabilisticMatrixCompletionEdgeCases:
    """Tests for edge cases."""

    @pytest.mark.parametrize(
        "n_rows,n_cols,missing_ratio,rank",
        [
            (10, 8, 0.01, 3),  # single missing entry (~1%)
            (20, 15, 0.7, 3),  # many missing (70%)
            (5, 4, 0.3, 2),  # small matrix
        ],
        ids=["single_missing", "many_missing", "small_matrix"],
    )
    def test_edge_case_scenarios(
        self, n_rows, n_cols, missing_ratio, rank, random_state
    ):
        """Test various edge case scenarios with parametrization."""
        np.random.seed(random_state)
        X = np.random.randn(n_rows, n_cols)

        if missing_ratio == 0.01:
            # Special case: single missing entry
            M = np.ones((n_rows, n_cols))
            M[n_rows // 2, n_cols // 2] = 0
        else:
            M = np.random.rand(n_rows, n_cols) > missing_ratio

        X_masked = apply_mask(X, M)

        model = ProbabilisticMatrixCompletion(rank=rank, random_state=random_state)
        model.fit(X_masked, M, fit_variance=True)
        X_pred = model.predict(X_masked, M)
        X_var = model.get_variance(M)

        assert X_pred.shape == X.shape
        assert np.isfinite(X_pred).all()
        assert X_var.shape == X.shape
        assert np.isfinite(X_var).all()

    @pytest.mark.parametrize("rank", [2, 5, 8])
    def test_different_ranks(self, rank, synthetic_data_small, random_state):
        """Test with different rank values."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(rank=rank, random_state=random_state)
        model.fit(X_masked, M, fit_variance=True)
        X_pred = model.predict(X_masked, M)
        X_var = model.get_variance(M)

        assert X_pred.shape == X_true.shape
        assert np.isfinite(X_pred).all()
        assert X_var.shape == X_true.shape
        assert np.isfinite(X_var).all()
