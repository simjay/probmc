"""
Bias-only baseline method.

Wrapper around surprise.BaselineOnly for bias-only predictions.
"""

from typing import Any

import numpy as np
import pandas as pd
from surprise import BaselineOnly, Dataset, Reader

from probmc.benchmarks.baselines.base import Baseline


class BiasOnlyBaseline(Baseline):
    """
    Bias-only method using global, user, and item biases.

    Predicts ratings as: r_ui = μ + b_u + b_i
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize bias-only baseline.

        Args:
            **kwargs: Additional parameters passed to surprise.BaselineOnly
        """
        super().__init__(**kwargs)
        self.baseline_model = None
        self.global_mean = None
        self.user_biases = None
        self.item_biases = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "BiasOnlyBaseline":
        """
        Fit bias-only model.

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

        # Filter params to only include those accepted by surprise.BaselineOnly
        # surprise.BaselineOnly accepts: bsl_options (dict with method, n_epochs, reg_u, reg_i)
        surprise_params = {}
        if "bsl_options" in self.params:
            surprise_params["bsl_options"] = self.params["bsl_options"]
        # Filter out any parameters that BaselineOnly doesn't accept (like rank, etc.)

        # Create and fit surprise.BaselineOnly model
        self.baseline_model = BaselineOnly(verbose=False, **surprise_params)
        trainset = dataset.build_full_trainset()
        self.baseline_model.fit(trainset)

        # Extract biases
        self.global_mean = trainset.global_mean
        self.user_biases = {}
        self.item_biases = {}
        for u in trainset.all_users():
            self.user_biases[u] = self.baseline_model.bu[u]
        for i in trainset.all_items():
            self.item_biases[i] = self.baseline_model.bi[i]

        self.is_fitted = True

        return self

    def predict(self, X: np.ndarray, M: np.ndarray, **kwargs) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Completed matrix
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_pred = np.full(X.shape, self.global_mean, dtype=np.float64)
        for u, bu in self.user_biases.items():
            X_pred[u, :] += bu
        for i, bi in self.item_biases.items():
            X_pred[:, i] += bi

        return X_pred

    @property
    def method_name(self) -> str:
        """Return method name."""
        return "bias_only"
