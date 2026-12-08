"""
SoftImpute baseline method.

Wrapper around fancyimpute.SoftImpute.
Reference: Mazumder R, Hastie T, Tibshirani R. 2010.
  Spectral Regularization Algorithms for Learning Large Incomplete Matrices.
  JMLR.
"""

import contextlib
import os
from typing import Any

import numpy as np
from fancyimpute import SoftImpute

from probmc.benchmarks.baselines.base import Baseline


class SoftImputeBaseline(Baseline):
    """
    SoftImpute baseline using nuclear norm minimization.

    Uses iterative soft-thresholded SVD for matrix completion.
    """

    def __init__(self, rank: int = 10, max_iters: int = 100, **kwargs: Any) -> None:
        """
        Initialize SoftImpute baseline.

        Args:
            rank: Maximum rank for SoftImpute approximation
            max_iters: Maximum iterations
            **kwargs: Additional parameters passed to fancyimpute.SoftImpute
        """
        super().__init__(**kwargs)
        self.rank = rank
        self.max_iters = max_iters
        self.softimpute_model = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "SoftImputeBaseline":
        """
        Fit SoftImpute model.

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        # Convert to NaN format for SoftImpute
        X_masked = X.copy()
        X_masked[M == 0] = np.nan

        params = {
            k: v
            for k, v in self.params.items()
            if k not in ("random_state", "max_rank")
        }
        self.softimpute_model = SoftImpute(
            max_iters=self.max_iters, max_rank=self.rank, verbose=False, **params
        )
        # Suppress verbose logging from fancyimpute.SoftImpute
        with open(os.devnull, "w") as devnull:
            with (
                contextlib.redirect_stdout(devnull),
                contextlib.redirect_stderr(devnull),
            ):
                self.X_completed = self.softimpute_model.fit_transform(X_masked)
        self.is_fitted = True

        return self

    def predict(self, X: np.ndarray, M: np.ndarray, **kwargs) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix (same as used in fit)
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Completed matrix
        """
        if not self.is_fitted or self.X_completed is None:
            raise ValueError("Model must be fitted before prediction")

        return self.X_completed

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "softimpute"
