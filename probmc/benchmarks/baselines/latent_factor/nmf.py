"""
NMF (Non-negative Matrix Factorization) baseline method.

Wrapper around surprise.NMF for non-negative matrix factorization.
Reference: Lee & Seung (2000), "Algorithms for Non-negative Matrix Factorization"
"""

from typing import Any

import numpy as np
import pandas as pd
from surprise import NMF, Dataset, Reader

from probmc.benchmarks.baselines.base import Baseline


class NMFBaseline(Baseline):
    """
    Non-negative Matrix Factorization baseline using Surprise NMF.

    Factorizes the rating matrix into non-negative user and item factor matrices.
    """

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 50,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        """
        Initialize NMF baseline.

        Args:
            n_factors: Number of latent factors
            n_epochs: Number of training epochs
            random_state: Random seed for reproducibility
            **kwargs: Additional parameters (unused, kept for interface compat)
        """
        super().__init__(**kwargs)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.nmf_model: NMF | None = None
        self.trainset: Any = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "NMFBaseline":
        """
        Fit NMF model.

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        # Convert to surprise format using vectorized numpy
        obs_rows, obs_cols = np.where(M == 1)
        df = pd.DataFrame(
            {
                "user": obs_rows,
                "item": obs_cols,
                "rating": X[obs_rows, obs_cols].astype(np.float64),
            }
        )

        observed = X[M == 1]
        margin = (observed.max() - observed.min()) * 10
        reader = Reader(rating_scale=(observed.min() - margin, observed.max() + margin))
        dataset = Dataset.load_from_df(df, reader)

        self.nmf_model = NMF(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            random_state=self.random_state,
            verbose=False,
        )
        self.trainset = dataset.build_full_trainset()
        self.nmf_model.fit(self.trainset)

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
            eval_mask: If provided, only predict these entries (faster).

        Returns:
            Completed matrix
        """
        if not self.is_fitted or self.nmf_model is None or self.trainset is None:
            raise ValueError("Model must be fitted before prediction")

        gm = float(self.trainset.global_mean)

        if eval_mask is not None:
            rows_idx, cols_idx = np.where(eval_mask == 1)
            if len(rows_idx) == 0:
                return np.full_like(X, gm, dtype=np.float64)

            vals = X[rows_idx, cols_idx].astype(np.float64)
            vals = np.where(np.isfinite(vals), vals, 0.0)
            testset = list(zip(rows_idx.tolist(), cols_idx.tolist(), vals.tolist()))

            X_pred = np.full_like(X, gm, dtype=np.float64)
            predictions = self.nmf_model.test(testset)
            for pred in predictions:
                X_pred[pred.uid, pred.iid] = pred.est
            return X_pred

        # Full matrix prediction via batch surprise.test()
        m, n = X.shape
        all_rows = np.repeat(np.arange(m), n)
        all_cols = np.tile(np.arange(n), m)
        testset = [(int(u), int(i), 0.0) for u, i in zip(all_rows, all_cols)]

        X_pred = np.full((m, n), gm, dtype=np.float64)
        predictions = self.nmf_model.test(testset)
        for pred in predictions:
            X_pred[pred.uid, pred.iid] = pred.est
        return X_pred

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "nmf"
