"""
Tests for IPS (Inverse Propensity Scoring) support in probmc.

Covers:
- Propensity estimation (marginal and logistic) from observation mask
- SNIPS weight computation
- LinearStructureLearner with ips_weighted=True (marginal and logistic)
- IterativeSVDResidualLearner and SGDResidualLearner with sample_weights
- ProbabilisticMatrixCompletion(ips_weighted=True) end-to-end
- Weighted conformal quantile
- MF-IPS baseline
"""

import numpy as np
import pytest

from probmc.core.propensity import (
    compute_snips_weights,
    estimate_propensities,
    estimate_propensities_logistic,
)
from probmc.core.residual import (
    IterativeSVDResidualLearner,
    SGDResidualLearner,
)
from probmc.core.structure import (
    LinearStructureLearner,
    StructureLearner,
)
from probmc.core.model import ProbabilisticMatrixCompletion


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mnar_data():
    """Small synthetic MNAR dataset for testing IPS."""
    rng = np.random.RandomState(42)
    n_users, n_items = 30, 20
    rank = 3

    U = rng.randn(n_users, rank)
    V = rng.randn(n_items, rank)
    X_true = U @ V.T + rng.randn(n_users, n_items) * 0.1

    item_popularity = np.linspace(0.2, 0.9, n_items)
    M = (rng.rand(n_users, n_items) < item_popularity[np.newaxis, :]).astype(np.int8)
    M[M.sum(axis=1) == 0, 0] = 1

    X = X_true.copy()
    X[M == 0] = np.nan
    return X, M, X_true


# ---------------------------------------------------------------------------
# Part 1: Propensity estimation (marginal)
# ---------------------------------------------------------------------------

class TestPropensityEstimation:

    def test_marginal_item_shape(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        assert W.shape == M.shape

    def test_marginal_item_positive(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        assert np.all(W > 0)

    def test_marginal_item_column_constant(self, mnar_data):
        """marginal_item should produce column-constant weights."""
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        for j in range(M.shape[1]):
            assert np.all(W[:, j] == W[0, j])

    def test_higher_observation_rate_lower_weight(self, mnar_data):
        """Items observed more should have lower IPS weights."""
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        obs_rate = M.sum(axis=0) / M.shape[0]
        high_obs = np.argmax(obs_rate)
        low_obs = np.argmin(obs_rate)
        if obs_rate[high_obs] > obs_rate[low_obs]:
            assert W[0, high_obs] < W[0, low_obs]

    def test_clipping(self):
        """Very sparse columns should be clipped at clip_min before SNIPS."""
        M = np.zeros((100, 5), dtype=np.int8)
        M[0, 0] = 1
        M[:, 1] = 1
        W = estimate_propensities(M, clip_min=0.05)
        assert W[0, 0] > W[0, 1]

    def test_snips_normalisation(self, mnar_data):
        """Marginal weights should be SNIPS-normalised (sum == N)."""
        _, M, _ = mnar_data
        W = estimate_propensities(M)
        assert W.sum() == pytest.approx(W.size, rel=1e-6)


# ---------------------------------------------------------------------------
# Part 1b: SNIPS weights
# ---------------------------------------------------------------------------

class TestSNIPSWeights:

    def test_shape_preserved(self):
        P = np.array([[0.5, 0.8], [0.3, 0.9]])
        W = compute_snips_weights(P)
        assert W.shape == P.shape

    def test_positive(self):
        P = np.array([[0.5, 0.8], [0.3, 0.9]])
        W = compute_snips_weights(P)
        assert np.all(W > 0)

    def test_self_normalised(self):
        """SNIPS weights should sum to the total number of entries."""
        rng = np.random.RandomState(0)
        P = rng.rand(10, 8) * 0.9 + 0.1
        W = compute_snips_weights(P, clip_min=0.01)
        assert W.sum() == pytest.approx(W.size, rel=1e-6)

    def test_lower_propensity_gets_higher_weight(self):
        P = np.array([[0.1, 0.9]])
        W = compute_snips_weights(P, clip_min=0.01)
        assert W[0, 0] > W[0, 1]


# ---------------------------------------------------------------------------
# Part 1c: Logistic propensity estimation
# ---------------------------------------------------------------------------

class TestLogisticPropensity:

    def test_shape_and_positivity(self, mnar_data):
        _, M, _ = mnar_data
        rng = np.random.RandomState(0)
        rank = 3
        U = rng.randn(M.shape[0], rank)
        V = rng.randn(M.shape[1], rank)
        W = estimate_propensities_logistic(M, U, V, clip_min=0.01, random_state=0)
        assert W.shape == M.shape
        assert np.all(W > 0)

    def test_snips_normalised(self, mnar_data):
        """Logistic weights should also be SNIPS-normalised."""
        _, M, _ = mnar_data
        rng = np.random.RandomState(0)
        rank = 3
        U = rng.randn(M.shape[0], rank)
        V = rng.randn(M.shape[1], rank)
        W = estimate_propensities_logistic(M, U, V, clip_min=0.01, random_state=0)
        assert W.sum() == pytest.approx(W.size, rel=1e-6)

    def test_differs_from_marginal(self, mnar_data):
        """Logistic propensities should differ from marginal (entry-varying)."""
        _, M, _ = mnar_data
        rng = np.random.RandomState(0)
        U = rng.randn(M.shape[0], 3)
        V = rng.randn(M.shape[1], 3)
        W_marginal = estimate_propensities(M)
        W_logistic = estimate_propensities_logistic(M, U, V, random_state=0)
        assert not np.allclose(W_marginal, W_logistic)

    def test_not_column_constant(self, mnar_data):
        """Logistic weights should vary across rows (user-dependent)."""
        _, M, _ = mnar_data
        rng = np.random.RandomState(0)
        U = rng.randn(M.shape[0], 3)
        V = rng.randn(M.shape[1], 3)
        W = estimate_propensities_logistic(M, U, V, random_state=0)
        col0 = W[:, 0]
        assert not np.all(col0 == col0[0])


# ---------------------------------------------------------------------------
# Part 2: LinearStructureLearner with ips_weighted=True
# ---------------------------------------------------------------------------

class TestLinearStructureLearnerIPS:

    def test_fit_predict_shape(self, mnar_data):
        X, M, _ = mnar_data
        sl = LinearStructureLearner(ips_weighted=True)
        sl.fit(X, M, rank=3, random_state=42)
        pred = sl.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_propensity_weights_exposed(self, mnar_data):
        """After fit, propensity_weights_ should be a valid weight matrix."""
        X, M, _ = mnar_data
        sl = LinearStructureLearner(ips_weighted=True)
        sl.fit(X, M, rank=3, random_state=42)
        assert sl.propensity_weights_ is not None
        assert sl.propensity_weights_.shape == M.shape
        assert np.all(sl.propensity_weights_ > 0)

    def test_no_weights_when_not_ips(self, mnar_data):
        """When ips_weighted=False (default), propensity_weights_ is None."""
        X, M, _ = mnar_data
        sl = LinearStructureLearner()
        sl.fit(X, M, rank=3, random_state=42)
        assert sl.propensity_weights_ is None

    def test_differs_from_plain_linear(self, mnar_data):
        """IPS-weighted regression should produce different predictions."""
        X, M, _ = mnar_data
        sl_plain = LinearStructureLearner()
        sl_plain.fit(X, M, rank=3, random_state=42)
        sl_ips = LinearStructureLearner(ips_weighted=True)
        sl_ips.fit(X, M, rank=3, random_state=42)
        assert not np.allclose(sl_plain.predict(), sl_ips.predict())

    def test_factory_only_linear(self):
        """Factory should only accept 'linear', not 'ips_linear'."""
        sl = StructureLearner.create("linear")
        assert isinstance(sl, LinearStructureLearner)
        with pytest.raises(ValueError):
            StructureLearner.create("ips_linear")

    def test_logistic_propensity_method(self, mnar_data):
        """propensity_method='logistic' should produce valid predictions."""
        X, M, _ = mnar_data
        sl = LinearStructureLearner(ips_weighted=True, propensity_method="logistic")
        sl.fit(X, M, rank=3, random_state=42)
        pred = sl.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))
        assert sl.propensity_weights_ is not None

    def test_logistic_differs_from_marginal(self, mnar_data):
        """Logistic and marginal propensity methods should give different results."""
        X, M, _ = mnar_data
        sl_m = LinearStructureLearner(ips_weighted=True, propensity_method="marginal")
        sl_m.fit(X, M, rank=3, random_state=42)
        sl_l = LinearStructureLearner(ips_weighted=True, propensity_method="logistic")
        sl_l.fit(X, M, rank=3, random_state=42)
        assert not np.allclose(sl_m.propensity_weights_, sl_l.propensity_weights_)

    def test_svd_decoupled_from_ips(self, mnar_data):
        """SVD latent factors should be identical to plain linear (no IPS in SVD)."""
        X, M, _ = mnar_data
        sl_plain = LinearStructureLearner()
        sl_plain.fit(X, M, rank=3, random_state=42)
        sl_ips = LinearStructureLearner(ips_weighted=True)
        sl_ips.fit(X, M, rank=3, random_state=42)
        np.testing.assert_allclose(sl_plain.U, sl_ips.U)
        np.testing.assert_allclose(sl_plain.V, sl_ips.V)


# ---------------------------------------------------------------------------
# Part 2b: Residual learners with sample_weights
# ---------------------------------------------------------------------------

class TestIterativeSVDWithWeights:

    def test_fit_predict_without_weights(self, mnar_data):
        """Unweighted path should still work."""
        X, M, _ = mnar_data
        learner = IterativeSVDResidualLearner(rank=3, max_iter=5, random_state=42)
        learner.fit(X, M, sample_weights=None)
        pred = learner.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_fit_predict_with_weights(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        learner = IterativeSVDResidualLearner(rank=3, max_iter=5, random_state=42)
        learner.fit(X, M, sample_weights=W)
        pred = learner.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_weighted_differs_from_unweighted(self, mnar_data):
        """IPS-weighted should produce different residuals than unweighted."""
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        l_plain = IterativeSVDResidualLearner(rank=3, max_iter=10, random_state=42)
        l_plain.fit(X, M, sample_weights=None)
        l_ips = IterativeSVDResidualLearner(rank=3, max_iter=10, random_state=42)
        l_ips.fit(X, M, sample_weights=W)
        assert not np.allclose(l_plain.predict(), l_ips.predict())


class TestSGDWithWeights:

    def test_fit_predict_without_weights(self, mnar_data):
        X, M, _ = mnar_data
        learner = SGDResidualLearner(rank=3, max_iter=10, lr=0.01, random_state=42)
        learner.fit(X, M, sample_weights=None)
        pred = learner.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_fit_predict_with_weights(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M)
        learner = SGDResidualLearner(rank=3, max_iter=10, lr=0.01, random_state=42)
        learner.fit(X, M, sample_weights=W)
        pred = learner.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))


# ---------------------------------------------------------------------------
# Part 2c: Full model with ips_weighted=True
# ---------------------------------------------------------------------------

class TestIPSWeightedModel:

    def test_ips_weighted_iterative_svd(self, mnar_data):
        """ips_weighted=True + iterative_svd should work end-to-end."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3, "max_iter": 5}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M)
        pred = model.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_ips_weighted_sgd(self, mnar_data):
        """ips_weighted=True + sgd should work end-to-end."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="sgd",
            residual_params={"sgd": {"rank": 3, "max_iter": 10, "lr": 0.01}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M)
        pred = model.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_ips_weighted_logistic(self, mnar_data):
        """ips_weighted=True + propensity_method='logistic' end-to-end."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3, "max_iter": 5}},
            ips_weighted=True,
            propensity_method="logistic",
            random_state=42,
        )
        model.fit(X, M)
        pred = model.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_ips_weighted_with_uq_holdout(self, mnar_data):
        """ips_weighted + UQ holdout should produce valid CIs."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3, "max_iter": 5}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True, cv=False)
        lower, upper = model.get_confidence_interval(0.95)
        assert np.all(upper >= lower)

    def test_ips_weighted_with_uq_cv(self, mnar_data):
        """ips_weighted + UQ cv+ should produce valid CIs."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3, "max_iter": 5}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True, cv=True)
        lower, upper = model.get_confidence_interval(0.95)
        assert np.all(upper >= lower)

    def test_ips_weighted_differs_from_unweighted(self, mnar_data):
        """ips_weighted should produce different predictions than default."""
        X, M, _ = mnar_data
        model_plain = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3, "max_iter": 5}},
            random_state=42,
        )
        model_plain.fit(X, M)
        model_ips = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3, "max_iter": 5}},
            ips_weighted=True,
            random_state=42,
        )
        model_ips.fit(X, M)
        assert not np.allclose(model_plain.predict(), model_ips.predict())


# ---------------------------------------------------------------------------
# Part 3: Weighted conformal quantile
# ---------------------------------------------------------------------------

class TestWeightedQuantile:

    def test_uniform_weights_matches_percentile(self):
        """Uniform weights should approximate np.percentile."""
        rng = np.random.RandomState(42)
        values = rng.randn(1000)
        weights = np.ones(1000)
        q = ProbabilisticMatrixCompletion._weighted_quantile(values, weights, 0.95)
        expected = np.percentile(values, 95)
        assert q == pytest.approx(expected, abs=0.1)

    def test_extreme_weight_shifts_quantile(self):
        """Concentrating weight on one value should pull quantile there."""
        values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        weights = np.array([0.001, 0.001, 0.001, 0.001, 100.0])
        q = ProbabilisticMatrixCompletion._weighted_quantile(values, weights, 0.5)
        assert q == pytest.approx(4.0)

    def test_quantile_monotonicity(self):
        """Higher quantile level should yield >= value."""
        rng = np.random.RandomState(42)
        values = rng.randn(200)
        weights = rng.rand(200) + 0.1
        q90 = ProbabilisticMatrixCompletion._weighted_quantile(values, weights, 0.90)
        q95 = ProbabilisticMatrixCompletion._weighted_quantile(values, weights, 0.95)
        assert q95 >= q90


# ---------------------------------------------------------------------------
# Part 4: Auto-weighted conformal from ips_weighted
# ---------------------------------------------------------------------------

class TestAutoWeightedConformal:

    def test_ips_weighted_produces_conformal_weights(self, mnar_data):
        """Model with ips_weighted should auto-populate conformal_weights."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True)
        assert model.conformal_weights is not None
        assert len(model.conformal_weights) == len(model.conformal_scores)

    def test_ips_weighted_cv_produces_conformal_weights(self, mnar_data):
        """CV+ with ips_weighted should also produce conformal_weights."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True, cv=True)
        assert model.conformal_weights is not None
        lower, upper = model.get_confidence_interval(0.95)
        assert np.all(upper >= lower)

    def test_confidence_interval_with_ips_weighted(self, mnar_data):
        """Confidence intervals should work with ips_weighted."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            ips_weighted=True,
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True)
        lower, upper = model.get_confidence_interval(0.95)
        assert lower.shape == X.shape
        assert upper.shape == X.shape
        assert np.all(upper >= lower)


class TestNoWeightsForNonIPS:

    def test_linear_no_conformal_weights(self, mnar_data):
        """Model with plain linear should have conformal_weights=None."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True)
        assert model.conformal_weights is None


# ---------------------------------------------------------------------------
# Part 5: MF-IPS baseline
# ---------------------------------------------------------------------------

class TestMFIPSBaseline:

    def test_fit_predict(self, mnar_data):
        """MF-IPS baseline should fit and predict."""
        from probmc.benchmarks.baselines.latent_factor.mf_ips import MFIPSBaseline

        X, M, _ = mnar_data
        model = MFIPSBaseline(n_factors=3, n_epochs=10, random_state=42)
        model.fit(X, M)
        X_pred = model.predict(X, M)
        assert X_pred.shape == X.shape
        assert np.all(np.isfinite(X_pred))

    def test_method_name(self):
        from probmc.benchmarks.baselines.latent_factor.mf_ips import MFIPSBaseline

        model = MFIPSBaseline()
        assert model.method_name == "mf_ips"

    def test_registry_access(self):
        from probmc.benchmarks.baselines.registry import get_baseline_class

        cls = get_baseline_class("mf_ips")
        assert cls.__name__ == "MFIPSBaseline"
