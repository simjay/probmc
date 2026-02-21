"""
Residual learners for probabilistic matrix completion.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from surprise import SVD, Dataset, Reader

from probmc.core.utils import validate_inputs


class ResidualLearner:
    """
    Base class for residual learners.

    Learns residuals from ΔX = X - f(U,V) using probabilistic methods.

    Supports multiple methods:
    - iterative_svd: Iterative SVD with hard rank truncation
    - sgd: Stochastic Gradient Descent matrix factorization
    """

    def __init__(self, method: str = "iterative_svd", rank: int = 10, **kwargs: Any) -> None:
        """
        Initialize residual learner.

        Args:
            method: Residual learning method ('iterative_svd', 'sgd')
            rank: Rank for matrix factorization
            **kwargs: Additional parameters
        """
        self.method = method
        self.rank = rank
        self.params = kwargs
        self.is_fitted = False

    def fit(self, X: np.ndarray, M: np.ndarray) -> "ResidualLearner":
        """
        Fit the residual learner.

        Args:
            X: Residual matrix (X - structured_predictions)
            M: Binary mask

        Returns:
            Self for chaining
        """
        raise NotImplementedError

    def predict(self) -> np.ndarray:
        """
        Predict residuals for all entries.

        Returns:
            Predicted residuals
        """
        raise NotImplementedError


class IterativeSVDResidualLearner(ResidualLearner):
    """
    Iterative SVD for residual learning.

    Uses iterative matrix completion with SVD decomposition.
    Properly handles missing values by using mean imputation initialization
    and iteratively refining only missing entries.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 10,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize IterativeSVD residual learner.

        Args:
            rank: Rank for SVD decomposition
            max_iter: Maximum iterations for refinement
            tol: Convergence tolerance
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="iterative_svd", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.svd_model = None
        self.X_completed = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "IterativeSVDResidualLearner":
        """
        Fit IterativeSVD model to residuals using iterative refinement.

        Args:
            X: Residual matrix (X - structured_predictions)
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        if np.any(M == 1):
            mean_value = np.mean(X[M == 1])
        else:
            mean_value = 0.0

        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        for _ in range(self.max_iter):
            self.svd_model = TruncatedSVD(
                n_components=self.rank, random_state=self.random_state
            )
            self.svd_model.fit(X_filled)

            X_reconstructed = self.svd_model.inverse_transform(
                self.svd_model.transform(X_filled)
            )

            X_old = X_filled.copy()
            X_filled[M == 0] = X_reconstructed[M == 0]

            if np.linalg.norm(X_filled - X_old) < self.tol:
                break

        self.X_completed = X_filled
        self.is_fitted = True

        return self

    def predict(self) -> np.ndarray:
        """
        Predict residuals using fitted IterativeSVD model.

        Returns:
            Predicted residuals
        """
        if not self.is_fitted or self.X_completed is None:
            raise ValueError("Model must be fitted before prediction")

        # Return the completed matrix from fitting
        return self.X_completed


class SGDResidualLearner(ResidualLearner):
    """
    Stochastic Gradient Descent for residual learning.

    Factorizes the residual matrix R ≈ U @ V.T by iterating over
    observed entries and performing SGD updates.  Uses Surprise's
    Cython-optimized SVD implementation under the hood for performance,
    scaling linearly with the number of observed entries and
    significantly faster than full-SVD approaches on large/sparse
    matrices.  When ``biased=True``, the prediction additionally
    includes global mean and per-user/per-item biases.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 50,
        lr: float = 0.01,
        lambda_reg: float = 0.02,
        biased: bool = False,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize SGD residual learner.

        Args:
            rank: Rank for matrix factorization
            max_iter: Maximum epochs over observed entries
            lr: Learning rate
            lambda_reg: L2 regularization coefficient
            biased: If True, learn user/item biases and global mean on top
                of the latent factors. Prediction becomes
                ``mu + b_u + b_i + U @ V.T`` instead of ``U @ V.T``.
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="sgd", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.biased = biased
        self.random_state = random_state

    def fit(self, X: np.ndarray, M: np.ndarray) -> "SGDResidualLearner":
        """
        Fit SGD model to residuals using Surprise's Cython-optimized SVD.

        Converts ``(X, M)`` to Surprise's (user, item, rating) format,
        runs ``SVD(biased=False)`` (pure latent-factor SGD without bias
        terms), then extracts the learned user/item factor matrices into
        ``self.U`` and ``self.V`` so that ``predict()`` returns
        ``U @ V.T``.

        Args:
            X: Residual matrix
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        n_rows, n_cols = X.shape

        # Convert (X, M) to Surprise (user, item, rating) format
        obs_rows, obs_cols = np.where(M == 1)
        ratings = X[obs_rows, obs_cols].astype(np.float64)

        df = pd.DataFrame({
            "user": obs_rows,
            "item": obs_cols,
            "rating": ratings,
        })

        rating_min = float(ratings.min()) if len(ratings) > 0 else -10.0
        rating_max = float(ratings.max()) if len(ratings) > 0 else 10.0
        margin = (rating_max - rating_min) * 10
        reader = Reader(rating_scale=(rating_min - margin, rating_max + margin))
        dataset = Dataset.load_from_df(df, reader)
        trainset = dataset.build_full_trainset()

        algo = SVD(
            n_factors=self.rank,
            n_epochs=self.max_iter,
            lr_all=self.lr,
            reg_all=self.lambda_reg,
            biased=self.biased,
            random_state=self.random_state or 0,
            verbose=False,
        )
        algo.fit(trainset)

        # Extract factor matrices.
        # Surprise stores factors indexed by internal ids; we need to map
        # them back to the original row/column indices.
        self.U = np.zeros((n_rows, self.rank), dtype=np.float64)
        self.V = np.zeros((n_cols, self.rank), dtype=np.float64)

        for inner_uid in range(trainset.n_users):
            raw_uid = trainset.to_raw_uid(inner_uid)
            self.U[raw_uid] = algo.pu[inner_uid]

        for inner_iid in range(trainset.n_items):
            raw_iid = trainset.to_raw_iid(inner_iid)
            self.V[raw_iid] = algo.qi[inner_iid]

        if self.biased:
            self._global_mean = algo.trainset.global_mean
            self._b_user = np.zeros(n_rows, dtype=np.float64)
            self._b_item = np.zeros(n_cols, dtype=np.float64)
            for inner_uid in range(trainset.n_users):
                self._b_user[trainset.to_raw_uid(inner_uid)] = algo.bu[inner_uid]
            for inner_iid in range(trainset.n_items):
                self._b_item[trainset.to_raw_iid(inner_iid)] = algo.bi[inner_iid]

        self.is_fitted = True
        return self

    def predict(self) -> np.ndarray:
        """
        Predict residuals using fitted U and V.

        Returns:
            Predicted residuals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        pred = self.U @ self.V.T
        if self.biased:
            pred += self._global_mean + self._b_user[:, None] + self._b_item[None, :]
        return pred
