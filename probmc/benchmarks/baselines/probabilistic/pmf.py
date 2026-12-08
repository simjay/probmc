"""
PMF (Probabilistic Matrix Factorization) baseline method.

Wrapper around Cornac's PMF implementation.
Reference: Mnih & Salakhutdinov (2007), "Probabilistic Matrix Factorization"
"""

from typing import Any, Optional

import numpy as np

from probmc.benchmarks.baselines.base import Baseline


class PMFBaseline(Baseline):
    """
    PMF (Probabilistic Matrix Factorization) baseline using Cornac.

    Wraps cornac.models.pmf.PMF for probabilistic matrix factorization
    via maximum a posteriori (MAP) estimation.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 100,
        learning_rate: float = 0.001,
        lambda_reg: float = 0.001,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        """
        Initialize PMF baseline.

        Args:
            rank: Number of latent factors (k)
            max_iter: Maximum number of training iterations
            learning_rate: Learning rate for SGD
            lambda_reg: Regularization parameter
            random_state: Random seed for reproducibility
            **kwargs: Additional parameters (unused)
        """
        super().__init__(**kwargs)
        self.rank = rank
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.lambda_reg = lambda_reg
        self.random_state = random_state
        self._model: Any = None
        self._train_set: Any = None
        self._global_mean: float = 0.0
        self._sigma_sq: float = 1.0
        self.X_shape: tuple[int, int] | None = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "PMFBaseline":
        """
        Fit PMF model using Cornac.

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        from cornac.data import Dataset as CornacDataset
        from cornac.models import PMF

        self.X_shape = X.shape
        m, n = X.shape

        observed = M.astype(bool)
        self._global_mean = float(X[observed].mean()) if observed.sum() > 0 else 0.0

        # Convert (X, M) to list of (user, item, rating) tuples
        rows_idx, cols_idx = np.where(observed)
        ratings = X[rows_idx, cols_idx].astype(np.float64)
        data = list(zip(rows_idx, cols_idx, ratings))

        # Build Cornac dataset
        self._train_set = CornacDataset.from_uir(data, seed=self.random_state)

        # Create and fit PMF model
        self._model = PMF(
            k=self.rank,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            lambda_reg=self.lambda_reg,
            seed=self.random_state,
            verbose=False,
        )
        self._model.fit(self._train_set)

        # Compute residual variance (sigma^2) on training entries for UQ
        residuals = []
        for i, j, r in zip(rows_idx, cols_idx, ratings):
            try:
                pred = self._model.score(int(i), int(j))
                if np.isfinite(pred):
                    residuals.append((r - pred) ** 2)
            except Exception:
                pass  # Cornac raises ScoreException for unseen users/items
        self._sigma_sq = float(np.mean(residuals)) if residuals else 1.0

        self.is_fitted = True
        return self

    def predict(
        self, X: np.ndarray, M: np.ndarray, eval_mask: Any = None, **kwargs: Any
    ) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix
            M: Binary mask (not used, kept for interface consistency)
            eval_mask: If provided, only predict these entries.

        Returns:
            Completed matrix
        """
        if not self.is_fitted or self._model is None:
            raise ValueError("Model must be fitted before prediction")

        m, n = self.X_shape  # type: ignore[misc]
        X_pred = np.full((m, n), self._global_mean, dtype=np.float64)

        if eval_mask is not None:
            rows_idx, cols_idx = np.where(eval_mask == 1)
        else:
            rows_idx = np.repeat(np.arange(m), n)
            cols_idx = np.tile(np.arange(n), m)

        if len(rows_idx) == 0:
            return X_pred

        for i, j in zip(rows_idx, cols_idx):
            try:
                score = self._model.score(int(i), int(j))
                if np.isfinite(score):
                    X_pred[i, j] = score
            except Exception:
                pass  # keep global mean fallback (Cornac raises ScoreException for unseen users/items)

        return X_pred

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "pmf"

    def supports_uq(self) -> bool:
        """PMF supports UQ via homoscedastic residual variance."""
        return True

    def get_variance(self, M: np.ndarray) -> Optional[np.ndarray]:
        """
        Return constant (homoscedastic) variance estimated from training residuals.

        PMF is a MAP estimator, so it does not produce per-entry posterior
        variance.  Instead we estimate sigma^2 = mean((r - r_hat)^2) on
        observed training entries and broadcast it to all predictions.

        Args:
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Variance matrix (same shape as predictions), constant value.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting variance")
        if self.X_shape is None:
            raise ValueError("Model must be fitted before getting variance")
        return np.full(self.X_shape, self._sigma_sq, dtype=np.float64)
