"""
Global mean baseline method.

Predicts the mean of observed entries for all cells.
Simplest possible baseline -- no external dependency needed.
"""

from typing import Any

import numpy as np

from probmc.benchmarks.baselines.base import Baseline


class GlobalMeanBaseline(Baseline):
    """
    Global mean baseline.

    Predicts the global mean of observed entries for every cell.
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize global mean baseline.

        Args:
            **kwargs: Additional parameters (unused, kept for interface consistency)
        """
        super().__init__(**kwargs)
        self.global_mean: float = 0.0

    def fit(self, X: np.ndarray, M: np.ndarray) -> "GlobalMeanBaseline":
        """
        Fit global mean model (compute mean of observed entries).

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        observed = M.astype(bool)
        if observed.sum() > 0:
            self.global_mean = float(X[observed].mean())
        else:
            self.global_mean = 0.0

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, M: np.ndarray, **kwargs: Any) -> np.ndarray:
        """
        Predict missing values (constant global mean).

        Args:
            X: Input matrix
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Matrix filled with the global mean
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        return np.full_like(X, self.global_mean, dtype=np.float64)

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "global_mean"
