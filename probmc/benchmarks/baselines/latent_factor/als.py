"""
ALS (Alternating Least Squares) baseline.

Wrapper around cmfrec for explicit ratings matrix factorization.
Reference: https://github.com/david-cortes/cmfrec
"""

from typing import Any

import numpy as np
import pandas as pd
from cmfrec import CMF

from probmc.benchmarks.baselines.base import Baseline


class ALSBaseline(Baseline):
    """
    ALS baseline using cmfrec (Collective Matrix Factorization).

    Uses cmfrec for explicit ratings matrix factorization without side info.
    """

    def __init__(
        self,
        rank: int = 10,
        reg: float = 0.01,
        max_iter: int = 15,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        """
        Initialize ALS baseline.

        Args:
            rank: Rank of factorization
            reg: Regularization parameter (maps to reg_param)
            max_iter: Maximum iterations (maps to maxiter)
            random_state: Random seed for reproducibility (maps to random_seed)
            **kwargs: Additional parameters passed to cmfrec.CMF
        """
        super().__init__(**kwargs)
        self.rank = rank
        self.reg = reg
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = None
        self.X_shape = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "ALSBaseline":
        """
        Fit ALS model.

        Args:
            X: Data matrix
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        self.X_shape = X.shape
        m, n = X.shape

        # Convert (X, M) to DataFrame using vectorized numpy
        obs_rows, obs_cols = np.where(M == 1)
        ratings = pd.DataFrame(
            {
                "UserId": obs_rows,
                "ItemId": obs_cols,
                "Rating": X[obs_rows, obs_cols].astype(np.float64),
            }
        )

        if len(ratings) == 0:
            raise ValueError("No observed values in the matrix")

        # cmfrec modifies data inplace; pass a copy
        ratings = ratings.copy()

        params = {
            k: v for k, v in self.params.items() if k not in ("random_state", "rank")
        }
        self.model = CMF(
            k=self.rank,
            k_main=0,
            k_user=0,
            k_item=0,
            lambda_=self.reg,
            maxiter=self.max_iter,
            random_state=self.random_state,
            verbose=False,
            **params,
        )
        self.model.fit(ratings)
        self._fill_value = float(ratings["Rating"].mean())
        self.is_fitted = True

        return self

    def predict(
        self, X: np.ndarray, M: np.ndarray, eval_mask: Any = None, **kwargs: Any
    ) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix (same as used in fit)
            M: Binary mask (not used, kept for interface consistency)
            eval_mask: Optional mask of entries to predict (for efficiency)

        Returns:
            Completed matrix
        """
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")

        m, n = self.X_shape

        gm = getattr(self, "_fill_value", 0.0)

        if eval_mask is not None:
            rows_idx, cols_idx = np.where(eval_mask == 1)
            if len(rows_idx) == 0:
                return np.full((m, n), gm, dtype=np.float64)
            # Batch predict only eval_mask entries
            preds_flat = np.asarray(
                self.model.predict(rows_idx, cols_idx), dtype=np.float64
            )
            preds_flat = np.nan_to_num(preds_flat, nan=gm, posinf=gm, neginf=gm)
            preds = np.full((m, n), gm, dtype=np.float64)
            preds[rows_idx, cols_idx] = preds_flat
            return preds

        # Full matrix prediction: predict all entries
        user_ids = np.repeat(np.arange(m), n)
        item_ids = np.tile(np.arange(n), m)
        preds_flat = np.asarray(
            self.model.predict(user_ids, item_ids), dtype=np.float64
        )
        preds_flat = np.nan_to_num(preds_flat, nan=gm, posinf=gm, neginf=gm)
        return preds_flat.reshape(m, n)

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "als"
