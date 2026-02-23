"""
Tests for core ProbMC model, structure, residual, and metrics.
Essential functionality tests consolidated from unittest/core/.
"""

import numpy as np
import pytest

from probmc.core.metrics import (
    compute_mae,
    compute_rmse,
)
from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.core.residual import SGDResidualLearner
from probmc.core.structure import LinearStructureLearner


def apply_mask(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply mask to matrix, setting missing entries to 0."""
    X_masked = X.copy()
    X_masked[M == 0] = 0
    return X_masked


class TestProbMCModelInit:
    """Tests for ProbabilisticMatrixCompletion initialization."""

    def test_probmc_model_init(self):
        """Test basic initialization."""
        model = ProbabilisticMatrixCompletion()

        assert model.structure_method == "linear"
        assert model.residual_method == "iterative_svd"
        assert not model.is_fitted

    def test_custom_initialization(self):
        """Test initialization with custom parameters."""
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="sgd",
            residual_params={"sgd": {"rank": 5}},
            normalize=False,
            random_state=42,
        )

        assert model.structure_method == "linear"
        assert model.residual_method == "sgd"
        assert model.normalize is False
        assert model.random_state == 42


class TestProbMCModelFitPredict:
    """Tests for ProbabilisticMatrixCompletion fit and predict."""

    def test_probmc_model_fit_and_predict(self, synthetic_data_small, random_state):
        """Test core fit/predict cycle."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            random_state=random_state,
        )

        model.fit(X_masked, M)

        assert model.is_fitted

        X_pred = model.predict()

        assert X_pred.shape == X_true.shape
        assert np.isfinite(X_pred).all()

    def test_probmc_uncertainty_estimation(self, synthetic_data_small, random_state):
        """Test uncertainty prediction."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            residual_params={"iterative_svd": {"rank": 3}}, random_state=random_state
        )
        model.fit(X_masked, M, estimate_variance=True)

        X_pred = model.predict()
        X_var = model.get_variance()

        assert X_pred.shape == X_true.shape
        assert X_var.shape == X_true.shape
        assert np.isfinite(X_pred).all()
        assert np.isfinite(X_var).all()
        assert (X_var >= 0).all()  # Variance should be non-negative

    def test_probmc_sgd_fit_and_predict(self, synthetic_data_small, random_state):
        """Test core fit/predict cycle with SGD residual."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="sgd",
            residual_params={"sgd": {"rank": 3, "max_iter": 30, "lr": 0.01}},
            random_state=random_state,
        )

        model.fit(X_masked, M)

        assert model.is_fitted
        X_pred = model.predict()

        assert X_pred.shape == X_true.shape
        assert np.isfinite(X_pred).all()

    def test_probmc_experiment_works(self, synthetic_data_small, random_state):
        """Test end-to-end experiment."""
        from probmc.benchmarks.experiments import AccuracyExperiment

        X_true, M = synthetic_data_small

        config = {
            "structure": {"method": "linear"},
            "residual": {"method": "iterative_svd"},
            "dataset": (X_true, M),
            "rank": 3,
        }

        exp = AccuracyExperiment.from_config(config, random_state=random_state)
        result = exp.run(use_test_split=False)

        assert result is not None
        assert "rmse" in result.metrics
        assert np.isfinite(result.metrics["rmse"])

    def test_predict_before_fit_raises_error(self, synthetic_data_small):
        """Test that predict before fit raises error."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion()

        with pytest.raises(ValueError, match="Model must be fitted"):
            model.predict()


class TestStructureLearnerBasic:
    """Tests for basic structure learner functionality."""

    def test_linear_structure_learner(self, synthetic_data_small, random_state):
        """Test LinearStructureLearner with new self-contained interface."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        learner = LinearStructureLearner()
        learner.fit(X_masked, M, rank=3, random_state=random_state)

        assert learner.is_fitted

        X_pred = learner.predict()

        assert X_pred.shape == X_true.shape
        assert np.isfinite(X_pred).all()

    def test_als_structure_learner(self, synthetic_data_small, random_state):
        """Test ALSStructureLearner with new self-contained interface."""
        from probmc.core.structure import ALSStructureLearner

        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        learner = ALSStructureLearner(n_iter=10, lambda_reg=0.1)
        learner.fit(X_masked, M, rank=3, random_state=random_state)

        assert learner.is_fitted

        X_pred = learner.predict()

        assert X_pred.shape == X_true.shape
        assert np.isfinite(X_pred).all()


class TestResidualLearnerBasic:
    """Tests for basic residual learner functionality."""

    def test_residual_learner_basic(self, synthetic_data_small, random_state):
        """Test basic SGD residual learner functionality."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        learner = SGDResidualLearner(rank=3, max_iter=20, lr=0.01, random_state=random_state)
        learner.fit(R, M)

        assert learner.is_fitted

        X_pred = learner.predict()

        assert X_pred.shape == X_true.shape
        assert np.isfinite(X_pred).all()

    def test_sgd_residual_learner_reduces_loss(self, synthetic_data_small, random_state):
        """Test that SGD residual learner actually reduces reconstruction error."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        R = X_masked.copy()

        learner = SGDResidualLearner(rank=3, max_iter=50, lr=0.01, random_state=random_state)
        learner.fit(R, M)

        X_pred = learner.predict()

        # Reconstruction error on observed entries should be lower than initial
        initial_err = np.sqrt(np.mean((R[M == 1]) ** 2))
        residual_err = np.sqrt(np.mean((R[M == 1] - X_pred[M == 1]) ** 2))
        assert residual_err < initial_err


class TestMetricsBasic:
    """Essential metric sanity checks."""

    def test_metrics_basic(self):
        """Test essential metric sanity checks (RMSE, MAE, NLL)."""
        X_true = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_pred = np.array([[1.1, 2.2], [2.9, 4.1]])
        M = np.ones_like(X_true)

        rmse = compute_rmse(X_true, X_pred, M)
        mae = compute_mae(X_true, X_pred, M)

        assert isinstance(rmse, (float, np.floating))
        assert isinstance(mae, (float, np.floating))
        assert rmse >= 0.0
        assert mae >= 0.0



# =============================================================================
# Unit tests -- individual layer persistence
# =============================================================================


class TestStructureLearnerPersistence:
    """Pickle roundtrip tests for each structure learner."""

    def test_pickle_linear(self, coat_dataset, tmp_path):
        """LinearStructureLearner survives pickle roundtrip."""
        import pickle

        X, M = coat_dataset
        learner = LinearStructureLearner()
        learner.fit(X, M, rank=5, random_state=42)
        pred_before = learner.predict()

        path = tmp_path / "linear.pkl"
        with open(path, "wb") as f:
            pickle.dump(learner, f)
        with open(path, "rb") as f:
            loaded = pickle.load(f)

        np.testing.assert_allclose(pred_before, loaded.predict())

    def test_pickle_als(self, coat_dataset, tmp_path):
        """ALSStructureLearner survives pickle roundtrip."""
        import pickle
        from probmc.core.structure import ALSStructureLearner

        X, M = coat_dataset
        learner = ALSStructureLearner(n_iter=10, lambda_reg=0.1)
        learner.fit(X, M, rank=5, random_state=42)
        pred_before = learner.predict()

        path = tmp_path / "als.pkl"
        with open(path, "wb") as f:
            pickle.dump(learner, f)
        with open(path, "rb") as f:
            loaded = pickle.load(f)

        np.testing.assert_allclose(pred_before, loaded.predict())


class TestResidualLearnerPersistence:
    """Pickle roundtrip tests for each residual learner."""

    def test_pickle_iterative_svd(self, coat_dataset, tmp_path):
        """IterativeSVDResidualLearner survives pickle roundtrip."""
        import pickle
        from probmc.core.residual import IterativeSVDResidualLearner

        X, M = coat_dataset
        learner = IterativeSVDResidualLearner(rank=5, max_iter=5)
        learner.fit(X, M)
        pred_before = learner.predict()

        path = tmp_path / "itersvd.pkl"
        with open(path, "wb") as f:
            pickle.dump(learner, f)
        with open(path, "rb") as f:
            loaded = pickle.load(f)

        np.testing.assert_allclose(pred_before, loaded.predict())

    def test_pickle_sgd(self, coat_dataset, tmp_path):
        """SGDResidualLearner survives pickle roundtrip."""
        import pickle

        X, M = coat_dataset
        learner = SGDResidualLearner(rank=5, max_iter=20, lr=0.01, random_state=42)
        learner.fit(X, M)
        pred_before = learner.predict()

        path = tmp_path / "sgd.pkl"
        with open(path, "wb") as f:
            pickle.dump(learner, f)
        with open(path, "rb") as f:
            loaded = pickle.load(f)

        np.testing.assert_allclose(pred_before, loaded.predict())



# =============================================================================
# Integration tests -- full model persistence
# =============================================================================


class TestModelPersistence:
    """Save/load roundtrip tests for full PMC model with all combos."""

    def test_save_load_linear_itersvd(self, coat_dataset, tmp_path):
        """Linear + IterativeSVD, no variance."""
        X, M = coat_dataset
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 5}},
            random_state=42,
        )
        model.fit(X, M)

        path = str(tmp_path / "model.pkl")
        model.save(path)
        loaded = ProbabilisticMatrixCompletion.load(path)

        np.testing.assert_allclose(
            model.predict(), loaded.predict()
        )

    def test_save_load_linear_itersvd_with_variance(self, coat_dataset, tmp_path):
        """Linear + IterativeSVD, with variance and conformal scores."""
        X, M = coat_dataset
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 5}},
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True)

        path = str(tmp_path / "model.pkl")
        model.save(path)
        loaded = ProbabilisticMatrixCompletion.load(path)

        np.testing.assert_allclose(
            model.predict(), loaded.predict()
        )
        np.testing.assert_allclose(
            model.get_variance(), loaded.get_variance()
        )
        np.testing.assert_allclose(
            model.conformal_scores, loaded.conformal_scores
        )

    def test_save_load_als_sgd(self, coat_dataset, tmp_path):
        """ALS + SGD, no variance."""
        X, M = coat_dataset
        model = ProbabilisticMatrixCompletion(
            structure_method="als",
            residual_method="sgd",
            structured_params={"als": {"n_iter": 10, "lambda_reg": 0.1}},
            residual_params={"sgd": {"rank": 5, "max_iter": 20, "lr": 0.01}},
            random_state=42,
        )
        model.fit(X, M)

        path = str(tmp_path / "model.pkl")
        model.save(path)
        loaded = ProbabilisticMatrixCompletion.load(path)

        np.testing.assert_allclose(
            model.predict(), loaded.predict()
        )

    def test_save_load_als_sgd_with_variance(self, coat_dataset, tmp_path):
        """ALS + SGD, with variance and conformal scores."""
        X, M = coat_dataset
        model = ProbabilisticMatrixCompletion(
            structure_method="als",
            residual_method="sgd",
            structured_params={"als": {"n_iter": 10, "lambda_reg": 0.1}},
            residual_params={"sgd": {"rank": 5, "max_iter": 20, "lr": 0.01}},
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True)

        path = str(tmp_path / "model.pkl")
        model.save(path)
        loaded = ProbabilisticMatrixCompletion.load(path)

        np.testing.assert_allclose(
            model.predict(), loaded.predict()
        )
        np.testing.assert_allclose(
            model.get_variance(), loaded.get_variance()
        )
        np.testing.assert_allclose(
            model.conformal_scores, loaded.conformal_scores
        )


# =============================================================================
# Conformal calibration
# =============================================================================


class TestConformalCalibration:
    """Tests for conformal calibration of uncertainty estimates."""

    def test_conformal_scores_are_valid(self, synthetic_data_small, random_state):
        """Conformal scores should be non-negative, finite, and non-empty."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            residual_params={"iterative_svd": {"rank": 3}}, random_state=random_state
        )
        model.fit(X_masked, M, estimate_variance=True)

        assert model.conformal_scores is not None
        assert len(model.conformal_scores) > 0
        assert np.all(model.conformal_scores >= 0)
        finite_scores = model.conformal_scores[np.isfinite(model.conformal_scores)]
        assert len(finite_scores) > 0

    def test_variance_estimation_produces_valid_output(self, synthetic_data_small, random_state):
        """Variance estimates should be finite, non-negative, and correctly shaped."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            residual_params={"iterative_svd": {"rank": 3}}, random_state=random_state
        )
        model.fit(X_masked, M, estimate_variance=True)

        X_var = model.get_variance()
        assert X_var.shape == X_true.shape
        assert np.isfinite(X_var).all()
        assert (X_var >= 0).all()

        lower, upper = model.get_confidence_interval(confidence_level=0.95)
        assert lower.shape == X_true.shape
        assert upper.shape == X_true.shape
        assert (upper >= lower).all()

    def test_holdout_calibration_method(self, synthetic_data_small, random_state):
        """Holdout mode should set calibration_method='holdout'."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            residual_params={"iterative_svd": {"rank": 3}}, random_state=random_state
        )
        model.fit(X_masked, M, estimate_variance=True, cv=False)

        assert model.calibration_method == "holdout"

    def test_cv_mode(self, synthetic_data_small, random_state):
        """CV+ mode should produce conformal scores covering all observed entries."""
        X_true, M = synthetic_data_small
        X_masked = apply_mask(X_true, M)

        model = ProbabilisticMatrixCompletion(
            residual_params={"iterative_svd": {"rank": 3}}, random_state=random_state
        )
        model.fit(X_masked, M, estimate_variance=True, cv=True)

        assert model.calibration_method == "cv+"
        assert model.conformal_scores is not None
        n_observed = int(M.sum())
        assert len(model.conformal_scores) == n_observed
        assert model.is_fitted
        assert model.has_variance

        X_var = model.get_variance()
        assert X_var.shape == X_true.shape
        assert np.isfinite(X_var).all()
        assert (X_var >= 0).all()

        lower, upper = model.get_confidence_interval(confidence_level=0.95)
        assert (upper >= lower).all()
