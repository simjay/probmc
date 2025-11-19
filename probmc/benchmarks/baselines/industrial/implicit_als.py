"""
Implicit ALS baseline - wrapper for the `implicit` library.

Requires implicit: ``pip install 'probmc[baselines-industrial]'``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.sparse import csr_matrix

# Check implicit availability
try:
    from implicit.als import AlternatingLeastSquares

    IMPLICIT_AVAILABLE = True
except ImportError:  # pragma: no cover - handled via ImportError path in __init__
    IMPLICIT_AVAILABLE = False


@dataclass
class _ImplicitALSConfig:
    """Configuration parameters for the Implicit ALS baseline."""

    rank: int = 50
    iterations: int = 30
    regularization: float = 0.1
    alpha: float = 1.0
    use_gpu: bool = False
    random_state: Optional[int] = None
    dtype: str = "float32"


class ImplicitALSBaseline:
    """
    Industrial-scale baseline using implicit matrix factorization.

    Treats observed entries as implicit feedback signals and trains an
    Alternating Least Squares model using the `implicit` library.
    """

    def __init__(
        self,
        rank: int = 50,
        iterations: int = 30,
        regularization: float = 0.1,
        alpha: float = 1.0,
        use_gpu: bool = False,
        random_state: Optional[int] = None,
        dtype: str = "float32",
    ):
        if not IMPLICIT_AVAILABLE:
            raise ImportError(
                "Implicit ALS requires the `implicit` library. "
                "Install with: pip install 'probmc[baselines-industrial]'"
            )

        self.config = _ImplicitALSConfig(
            rank=rank,
            iterations=iterations,
            regularization=regularization,
            alpha=alpha,
            use_gpu=use_gpu,
            random_state=random_state,
            dtype=dtype,
        )

        self._model: Optional[AlternatingLeastSquares] = None
        self._user_factors: Optional[np.ndarray] = None
        self._item_factors: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Fitting & prediction
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, M: np.ndarray) -> "ImplicitALSBaseline":
        """
        Fit the implicit ALS model.

        Args:
            X: Dense ratings/interaction matrix (users × items)
            M: Binary mask (1 for observed entries, 0 otherwise)
        """
        if X.shape != M.shape:
            raise ValueError(
                f"X and M must have the same shape. Got {X.shape} vs {M.shape}."
            )

        rows, cols = np.nonzero(M)
        if rows.size == 0:
            raise ValueError("Mask M has no observed entries.")

        values = X[rows, cols].astype(np.float32, copy=False)
        if np.any(values < 0):
            raise ValueError("Implicit ALS expects non-negative interaction values.")

        if self.config.alpha != 1.0:
            values = values * self.config.alpha

        confidence = csr_matrix(
            (values, (rows, cols)), shape=X.shape, dtype=self.config.dtype
        )

        self._model = AlternatingLeastSquares(
            factors=self.config.rank,
            regularization=self.config.regularization,
            iterations=self.config.iterations,
            use_gpu=self.config.use_gpu,
            random_state=self.config.random_state,
            dtype=self.config.dtype,
        )

        # implicit expects item-user matrix
        self._model.fit(confidence.T.tocsr(), show_progress=False)

        self._user_factors = np.array(self._model.user_factors)
        self._item_factors = np.array(self._model.item_factors)
        return self

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Predict scores for all user-item pairs.

        Args:
            X: Original matrix (unused, kept for API consistency)
            M: Mask matrix (unused at prediction time)

        Returns:
            Dense matrix of predicted interaction scores.
        """
        if self._user_factors is None or self._item_factors is None:
            raise ValueError("Model must be fitted before calling predict().")

        # Note: Since we fit on confidence.T (item-user), model.user_factors
        # are items and model.item_factors are users. To get (users × items),
        # we need item_factors @ user_factors.T
        return np.dot(self._item_factors, self._user_factors.T)

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------
    def get_factors(self) -> tuple[np.ndarray, np.ndarray]:
        """Return learned user and item factors."""
        if self._user_factors is None or self._item_factors is None:
            raise ValueError("Model must be fitted before retrieving factors.")
        return self._user_factors, self._item_factors
