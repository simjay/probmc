"""Tests for core metrics (Phase 4)."""

import numpy as np
import pytest

from probmc.core.metrics import (
    bootstrap_ci,
    compute_calibration_error,
    compute_selective_risk,
)


def test_compute_selective_risk():
    rng = np.random.default_rng(42)
    n, m = 20, 10
    X_true = rng.standard_normal((n, m))
    X_pred = X_true + 0.1 * rng.standard_normal((n, m))
    X_var = np.abs(rng.standard_normal((n, m))) + 0.1
    M = np.ones((n, m))
    out = compute_selective_risk(X_true, X_pred, X_var, M, fractions=(0.3, 0.5, 1.0))
    assert isinstance(out, dict)
    assert 0.3 in out and 0.5 in out and 1.0 in out
    for f, rmse in out.items():
        assert np.isfinite(rmse)
        assert rmse >= 0


def test_compute_calibration_error():
    rng = np.random.default_rng(42)
    n, m = 30, 15
    X_true = rng.standard_normal((n, m))
    X_pred = X_true + 0.2 * rng.standard_normal((n, m))
    X_var = np.full((n, m), 0.04)
    M = np.ones((n, m))
    err = compute_calibration_error(X_true, X_pred, X_var, M, n_bins=5)
    assert np.isfinite(err)
    assert err >= 0


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    values = rng.standard_normal(100)
    lo, hi = bootstrap_ci(values, alpha=0.05, n_bootstrap=500, random_state=1)
    assert lo < hi
    assert np.isfinite(lo) and np.isfinite(hi)
    mean = np.mean(values)
    assert lo <= mean <= hi or abs(mean - (lo + hi) / 2) < 0.5


def test_bootstrap_ci_empty():
    lo, hi = bootstrap_ci(np.array([]))
    assert np.isnan(lo) and np.isnan(hi)


