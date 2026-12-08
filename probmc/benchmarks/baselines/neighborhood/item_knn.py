"""
Item-kNN baseline method.

Wrapper around surprise.KNNBaseline for item-based collaborative filtering.
Reference: Sarwar et al. (2001), "Item-based collaborative filtering recommendation algorithms"
"""

from typing import Any

import numpy as np
import pandas as pd
from surprise import Dataset, KNNBaseline, Reader

from probmc.benchmarks.baselines.base import Baseline


class ItemKNNBaseline(Baseline):
    """
    Item-kNN baseline using item-based collaborative filtering.

    Uses KNNBaseline from surprise library with user_based=False.
    """

    def __init__(self, k: int = 40, **kwargs: Any) -> None:
        """
        Initialize Item-kNN baseline.

        Args:
            k: Number of nearest neighbors
            **kwargs: Additional parameters passed to surprise.KNNBaseline
        """
        super().__init__(**kwargs)
        self.k = k
        self.knn_model = None
        self.trainset = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "ItemKNNBaseline":
        """
        Fit Item-kNN model.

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

        # Create Dataset
        observed = X[M == 1]
        margin = (observed.max() - observed.min()) * 10
        reader = Reader(rating_scale=(observed.min() - margin, observed.max() + margin))
        dataset = Dataset.load_from_df(df, reader)

        # Create and fit KNNBaseline model with item-based similarity
        sim_options = {"name": "pearson", "user_based": False, "min_support": 1}
        params = {k: v for k, v in self.params.items() if k != "random_state"}
        self.knn_model = KNNBaseline(
            k=self.k, sim_options=sim_options, verbose=False, **params
        )
        self.trainset = dataset.build_full_trainset()
        self.knn_model.fit(self.trainset)

        self.is_fitted = True

        return self

    def predict(
        self, X: np.ndarray, M: np.ndarray, eval_mask=None, **kwargs: Any
    ) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix
            M: Binary mask (not used, kept for interface consistency)
            eval_mask: If provided, only predict these entries (faster). Entries
                outside eval_mask are filled with global_mean.

        Returns:
            Completed matrix
        """
        if not self.is_fitted or self.knn_model is None or self.trainset is None:
            raise ValueError("Model must be fitted before prediction")

        gm = float(self.trainset.global_mean)

        if eval_mask is not None:
            # Batch prediction: only predict eval_mask entries via surprise.test()
            rows_idx, cols_idx = np.where(eval_mask == 1)
            if len(rows_idx) == 0:
                return np.full_like(X, gm)

            vals = X[rows_idx, cols_idx].astype(np.float64)
            vals = np.where(np.isfinite(vals), vals, 0.0)
            testset = list(zip(rows_idx.tolist(), cols_idx.tolist(), vals.tolist()))

            X_pred = np.full_like(X, gm)
            predictions = self.knn_model.test(testset)
            for pred in predictions:
                X_pred[pred.uid, pred.iid] = pred.est
            return X_pred

        # Full matrix prediction via batch surprise.test()
        m, n = X.shape
        all_rows = np.repeat(np.arange(m), n)
        all_cols = np.tile(np.arange(n), m)
        testset = [(int(u), int(i), 0.0) for u, i in zip(all_rows, all_cols)]

        X_pred = np.full((m, n), gm, dtype=np.float64)
        predictions = self.knn_model.test(testset)
        for pred in predictions:
            X_pred[pred.uid, pred.iid] = pred.est
        return X_pred

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "item_knn"
