"""
Biased MF (SVD) baseline method.

Wrapper around surprise.SVD for biased matrix factorization.
Predicts: r_ui = mu + b_u + b_i + U_u . V_i
Reference: Koren et al. (2009), "Matrix Factorization Techniques for Recommender Systems"
"""

from typing import Any

import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader

from probmc.benchmarks.baselines.base import Baseline


class BiasedMFBaseline(Baseline):
    """
    Biased Matrix Factorization baseline using Surprise SVD.

    Learns user/item biases plus latent factor interaction:
    r_ui = mu + b_u + b_i + U_u^T V_i
    """

    def __init__(
        self,
        n_factors: int = 10,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        """
        Initialize Biased MF baseline.

        Args:
            n_factors: Number of latent factors
            n_epochs: Number of training epochs
            lr_all: Learning rate for all parameters
            reg_all: Regularization for all parameters
            random_state: Random seed for reproducibility
            **kwargs: Additional parameters (unused, kept for interface compat)
        """
        super().__init__(**kwargs)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.random_state = random_state
        self.svd_model: SVD | None = None
        self.trainset: Any = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "BiasedMFBaseline":
        """
        Fit Biased MF model.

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

        self.svd_model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
            verbose=False,
        )
        self.trainset = dataset.build_full_trainset()
        self.svd_model.fit(self.trainset)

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
        if not self.is_fitted or self.svd_model is None or self.trainset is None:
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
            predictions = self.svd_model.test(testset)
            for pred in predictions:
                X_pred[pred.uid, pred.iid] = pred.est
            return X_pred

        # Full matrix prediction via batch surprise.test()
        m, n = X.shape
        all_rows = np.repeat(np.arange(m), n)
        all_cols = np.tile(np.arange(n), m)
        testset = [(int(u), int(i), 0.0) for u, i in zip(all_rows, all_cols)]

        X_pred = np.full((m, n), gm, dtype=np.float64)
        predictions = self.svd_model.test(testset)
        for pred in predictions:
            X_pred[pred.uid, pred.iid] = pred.est
        return X_pred

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "biased_mf"
