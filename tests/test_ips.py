"""
Tests for IPS (Inverse Propensity Scoring) support in probmc.

Covers:
- Propensity estimation from observation mask
- IPS-aware structure learner (ips_linear)
- Automatic weighted conformal calibration via propensity_weights_
- Weighted conformal quantile
- MF-IPS baseline
"""

import numpy as np
import pytest

from probmc.core.propensity import estimate_propensities
from probmc.core.structure import (
    IPSLinearStructureLearner,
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
# Part 1: Propensity estimation
# ---------------------------------------------------------------------------

class TestPropensityEstimation:

    def test_marginal_item_shape(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M, method="marginal_item")
        assert W.shape == M.shape

    def test_marginal_item_positive(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M, method="marginal_item")
        assert np.all(W > 0)

    def test_marginal_item_column_constant(self, mnar_data):
        """marginal_item should produce column-constant weights."""
        X, M, _ = mnar_data
        W = estimate_propensities(M, method="marginal_item")
        for j in range(M.shape[1]):
            assert np.all(W[:, j] == W[0, j])

    def test_marginal_joint_shape(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M, method="marginal_joint")
        assert W.shape == M.shape

    def test_marginal_joint_positive(self, mnar_data):
        X, M, _ = mnar_data
        W = estimate_propensities(M, method="marginal_joint")
        assert np.all(W > 0)

    def test_higher_observation_rate_lower_weight(self, mnar_data):
        """Items observed more should have lower IPS weights."""
        X, M, _ = mnar_data
        W = estimate_propensities(M, method="marginal_item")
        obs_rate = M.sum(axis=0) / M.shape[0]
        high_obs = np.argmax(obs_rate)
        low_obs = np.argmin(obs_rate)
        if obs_rate[high_obs] > obs_rate[low_obs]:
            assert W[0, high_obs] < W[0, low_obs]

    def test_clipping(self):
        """Very sparse columns should be clipped."""
        M = np.zeros((100, 5), dtype=np.int8)
        M[0, 0] = 1
        M[:, 1] = 1
        W = estimate_propensities(M, method="marginal_item", clip_min=0.05)
        assert W[0, 0] == pytest.approx(1.0 / 0.05)

    def test_unknown_method_raises(self, mnar_data):
        X, M, _ = mnar_data
        with pytest.raises(ValueError, match="Unknown propensity method"):
            estimate_propensities(M, method="nonexistent")


# ---------------------------------------------------------------------------
# Part 2: IPS-aware structure learners
# ---------------------------------------------------------------------------

class TestIPSLinearStructureLearner:

    def test_fit_predict_shape(self, mnar_data):
        X, M, _ = mnar_data
        sl = IPSLinearStructureLearner()
        sl.fit(X, M, rank=3, random_state=42)
        pred = sl.predict()
        assert pred.shape == X.shape
        assert np.all(np.isfinite(pred))

    def test_propensity_weights_exposed(self, mnar_data):
        """After fit, propensity_weights_ should be a valid weight matrix."""
        X, M, _ = mnar_data
        sl = IPSLinearStructureLearner()
        sl.fit(X, M, rank=3, random_state=42)
        assert sl.propensity_weights_ is not None
        assert sl.propensity_weights_.shape == M.shape
        assert np.all(sl.propensity_weights_ > 0)

    def test_differs_from_plain_linear(self, mnar_data):
        """IPS-weighted regression should produce different predictions."""
        X, M, _ = mnar_data
        sl_plain = LinearStructureLearner()
        sl_plain.fit(X, M, rank=3, random_state=42)
        sl_ips = IPSLinearStructureLearner()
        sl_ips.fit(X, M, rank=3, random_state=42)
        assert not np.allclose(sl_plain.predict(), sl_ips.predict())

    def test_factory_creation(self):
        sl = StructureLearner.create("ips_linear")
        assert isinstance(sl, IPSLinearStructureLearner)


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
# Part 4: Auto-weighted conformal from structure learner
# ---------------------------------------------------------------------------

class TestAutoWeightedConformal:

    def test_ips_linear_produces_conformal_weights(self, mnar_data):
        """Model with ips_linear should auto-populate conformal_weights."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="ips_linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True)
        assert model.conformal_weights is not None
        assert len(model.conformal_weights) == len(model.conformal_scores)

    def test_ips_linear_cv_produces_conformal_weights(self, mnar_data):
        """CV+ with ips_linear should also produce conformal_weights."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="ips_linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
            random_state=42,
        )
        model.fit(X, M, estimate_variance=True, cv=True)
        assert model.conformal_weights is not None
        lower, upper = model.get_confidence_interval(0.95)
        assert np.all(upper >= lower)

    def test_confidence_interval_with_ips_linear(self, mnar_data):
        """Confidence intervals should work with ips_linear."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="ips_linear",
            residual_method="iterative_svd",
            residual_params={"iterative_svd": {"rank": 3}},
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

    def test_als_no_conformal_weights(self, mnar_data):
        """Model with plain als should have conformal_weights=None."""
        X, M, _ = mnar_data
        model = ProbabilisticMatrixCompletion(
            structure_method="als",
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
