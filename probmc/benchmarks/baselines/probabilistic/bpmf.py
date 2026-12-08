"""
BPMF (Bayesian Probabilistic Matrix Factorization) baseline method.

Wrapper around SMURFF's BPMFSession for Bayesian matrix factorization via MCMC.
Reference: Salakhutdinov & Mnih (2008),
  "Bayesian Probabilistic Matrix Factorization using Markov chain Monte Carlo"
"""

import contextlib
import io
import os
import tempfile
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from probmc.benchmarks.baselines.base import Baseline


class BPMFBaseline(Baseline):
    """
    BPMF (Bayesian Probabilistic Matrix Factorization) baseline using SMURFF.

    Uses Gibbs sampling via SMURFF's BPMFSession to obtain posterior samples
    of user/item factor matrices. Predictions are the posterior mean.
    """

    def __init__(
        self,
        rank: int = 10,
        burnin: int = 50,
        nsamples: int = 50,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        """
        Initialize BPMF baseline.

        Args:
            rank: Number of latent factors (num_latent)
            burnin: Number of burn-in iterations to discard
            nsamples: Number of posterior samples to collect
            random_state: Random seed for reproducibility
            **kwargs: Additional parameters (unused)
        """
        super().__init__(**kwargs)
        self.rank = rank
        self.burnin = burnin
        self.nsamples = nsamples
        self.random_state = random_state
        self._predictions: np.ndarray | None = None
        self._variance: np.ndarray | None = None
        self._global_mean: float = 0.0
        self.X_shape: tuple[int, int] | None = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "BPMFBaseline":
        """
        Fit BPMF model using SMURFF.

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        import smurff

        self.X_shape = X.shape
        m, n = X.shape

        observed = M.astype(bool)
        self._global_mean = float(X[observed].mean()) if observed.sum() > 0 else 0.0

        # Convert observed entries to sparse matrix (SMURFF input format)
        rows_idx, cols_idx = np.where(observed)
        ratings = X[rows_idx, cols_idx].astype(np.float64)
        train_sparse = sp.coo_matrix((ratings, (rows_idx, cols_idx)), shape=(m, n))

        # Create test matrix with all entries to get full prediction matrix
        all_rows = np.repeat(np.arange(m), n)
        all_cols = np.tile(np.arange(n), m)
        # Use zeros as placeholder values (only need coords for prediction)
        all_vals = np.zeros(m * n, dtype=np.float64)
        test_sparse = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(m, n))

        # Run BPMF session in a temp directory for save files
        with tempfile.TemporaryDirectory() as tmpdir:
            session = smurff.BPMFSession(
                Ytrain=train_sparse,
                Ytest=test_sparse,
                num_latent=self.rank,
                burnin=self.burnin,
                nsamples=self.nsamples,
                seed=self.random_state,
                verbose=0,
                save_name=os.path.join(tmpdir, "bpmf_save"),
            )
            # Suppress SMURFF's internal tqdm progress bar
            with (
                contextlib.redirect_stderr(io.StringIO()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                predictions = session.run()

        # Build prediction and variance matrices from SMURFF predictions
        self._predictions = np.full((m, n), self._global_mean, dtype=np.float64)
        # Default variance: use a large fallback for entries without predictions
        self._variance = np.full((m, n), np.nan, dtype=np.float64)
        for pred in predictions:
            i, j = pred.coords
            self._predictions[i, j] = pred.pred_avg
            self._variance[i, j] = pred.var

        # Fill any remaining NaN variance entries with the mean variance
        valid_var = self._variance[~np.isnan(self._variance)]
        fallback = float(valid_var.mean()) if len(valid_var) > 0 else 1.0
        self._variance = np.where(np.isnan(self._variance), fallback, self._variance)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, M: np.ndarray, **kwargs: Any) -> np.ndarray:
        """
        Predict missing values (posterior mean).

        Args:
            X: Input matrix (same as used in fit)
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Completed matrix (posterior mean from MCMC samples)
        """
        if not self.is_fitted or self._predictions is None:
            raise ValueError("Model must be fitted before prediction")

        return self._predictions

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "bpmf"

    def supports_uq(self) -> bool:
        """BPMF supports UQ via posterior variance from MCMC samples."""
        return True

    def get_variance(self, M: np.ndarray) -> Optional[np.ndarray]:
        """
        Return per-entry posterior variance from MCMC samples.

        Args:
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Variance matrix (same shape as predictions)
        """
        if not self.is_fitted or self._variance is None:
            raise ValueError("Model must be fitted before getting variance")
        return self._variance
