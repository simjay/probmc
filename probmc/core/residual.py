"""
Residual learners for probabilistic matrix completion.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from probmc.core.utils import validate_inputs


class ResidualLearner:
    """
    Base class for residual learners.

    Learns residuals from ΔX = X - f(U,V) using probabilistic methods.

    Supports multiple methods:
    - iterative_svd: Iterative SVD with hard rank truncation
    - sgd: Stochastic Gradient Descent matrix factorization

    Both methods accept an optional ``sample_weights`` array.  When
    provided, the fitting procedure applies IPS weighting so that the
    approximation targets the debiased population distribution.
    """

    def __init__(
        self, method: str = "iterative_svd", rank: int = 10, **kwargs: Any
    ) -> None:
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

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "ResidualLearner":
        """
        Fit the residual learner.

        Args:
            X: Residual matrix (X - structured_predictions)
            M: Binary mask
            sample_weights: Optional per-entry IPS weights (same shape as X).
                When provided, the learner uses weighted fitting.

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

    def predict_entries(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Score aligned row and column indices."""
        raise NotImplementedError


class IterativeSVDResidualLearner(ResidualLearner):
    """
    Iterative SVD for residual learning.

    Uses iterative matrix completion with SVD decomposition.
    Properly handles missing values by using mean imputation initialization
    and iteratively refining only missing entries.

    When ``sample_weights`` is provided to :meth:`fit`, observed residuals
    are scaled by SNIPS weights before each SVD step so that the low-rank
    approximation targets the reweighted (debiased) population residuals.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 10,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(method="iterative_svd", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.svd_model = None
        self.X_completed = None

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "IterativeSVDResidualLearner":
        validate_inputs(X, M)

        if np.any(M == 1):
            if sample_weights is not None:
                w_obs = sample_weights[M == 1]
                mean_value = float(np.average(X[M == 1], weights=w_obs))
            else:
                mean_value = np.mean(X[M == 1])
        else:
            mean_value = 0.0

        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        for _ in range(self.max_iter):
            if sample_weights is not None:
                X_weighted = X_filled.copy()
                X_weighted[M == 1] = X_filled[M == 1] * sample_weights[M == 1]
            else:
                X_weighted = X_filled

            self.svd_model = TruncatedSVD(
                n_components=self.rank, random_state=self.random_state
            )
            self.svd_model.fit(X_weighted)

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
        if not self.is_fitted or self.X_completed is None:
            raise ValueError("Model must be fitted before prediction")
        return self.X_completed

    def predict_entries(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.X_completed is None:
            raise ValueError("Model must be fitted before prediction")
        return self.X_completed[rows, cols]


class SGDResidualLearner(ResidualLearner):
    """
    Stochastic Gradient Descent for residual learning.

    Factorizes the residual matrix R ≈ U @ V.T by iterating over
    observed entries.

    When ``sample_weights`` is *not* provided, uses Surprise's
    Cython-optimized SVD implementation for performance.  When
    ``sample_weights`` *is* provided, falls back to a PyTorch SGD loop
    with per-entry IPS-weighted MSE loss.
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
        super().__init__(method="sgd", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.biased = biased
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "SGDResidualLearner":
        validate_inputs(X, M)

        if sample_weights is not None:
            return self._fit_weighted(X, M, sample_weights)
        return self._fit_surprise(X, M)

    def _fit_surprise(self, X: np.ndarray, M: np.ndarray) -> "SGDResidualLearner":
        """Unweighted path using Surprise's Cython-optimized SVD."""
        from surprise import SVD, Dataset, Reader

        n_rows, n_cols = X.shape

        obs_rows, obs_cols = np.where(M == 1)
        ratings = X[obs_rows, obs_cols].astype(np.float64)

        df = pd.DataFrame(
            {
                "user": obs_rows,
                "item": obs_cols,
                "rating": ratings,
            }
        )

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

    def _fit_weighted(
        self, X: np.ndarray, M: np.ndarray, sample_weights: np.ndarray
    ) -> "SGDResidualLearner":
        """IPS-weighted path using PyTorch SGD with per-entry weighted MSE."""
        import torch
        import torch.nn as nn

        if self.random_state is not None:
            torch.manual_seed(self.random_state)

        n_rows, n_cols = X.shape
        obs_rows, obs_cols = np.where(M == 1)
        ratings = X[obs_rows, obs_cols].astype(np.float32)
        w = sample_weights[obs_rows, obs_cols].astype(np.float32)

        users_t = torch.from_numpy(obs_rows.astype(np.int64))
        items_t = torch.from_numpy(obs_cols.astype(np.int64))
        ratings_t = torch.from_numpy(ratings)
        weights_t = torch.from_numpy(w)

        user_emb = nn.Embedding(n_rows, self.rank)
        item_emb = nn.Embedding(n_cols, self.rank)
        nn.init.xavier_normal_(user_emb.weight)
        nn.init.xavier_normal_(item_emb.weight)

        if self.biased:
            mu_init = float(np.mean(ratings))
            global_bias = nn.Parameter(torch.tensor([mu_init], dtype=torch.float32))
            user_bias = nn.Embedding(n_rows, 1)
            item_bias = nn.Embedding(n_cols, 1)
            nn.init.zeros_(user_bias.weight)
            nn.init.zeros_(item_bias.weight)
            params = (
                list(user_emb.parameters())
                + list(item_emb.parameters())
                + [global_bias]
                + list(user_bias.parameters())
                + list(item_bias.parameters())
            )
        else:
            global_bias = None
            user_bias = None
            item_bias = None
            params = list(user_emb.parameters()) + list(item_emb.parameters())

        optimizer = torch.optim.SGD(params, lr=self.lr, weight_decay=self.lambda_reg)
        loss_fn = nn.MSELoss(reduction="none")

        n_obs = len(ratings)
        batch_size = min(4096, n_obs)

        for _ in range(self.max_iter):
            perm = torch.randperm(n_obs)
            for start in range(0, n_obs, batch_size):
                idx = perm[start : start + batch_size]
                u_e = user_emb(users_t[idx])
                i_e = item_emb(items_t[idx])
                dot = (u_e * i_e).sum(dim=1)
                if self.biased and global_bias is not None:
                    bu = user_bias(users_t[idx]).squeeze(-1)
                    bi = item_bias(items_t[idx]).squeeze(-1)
                    pred = global_bias + bu + bi + dot
                else:
                    pred = dot
                per_sample = loss_fn(pred, ratings_t[idx])
                loss = torch.mean(weights_t[idx] * per_sample)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            self.U = user_emb.weight.numpy().copy()
            self.V = item_emb.weight.numpy().copy()
            if self.biased and global_bias is not None:
                self._global_mean = float(global_bias.detach().cpu().numpy()[0])
                self._b_user = (
                    user_bias.weight.detach().cpu().numpy().reshape(-1).copy()
                )
                self._b_item = (
                    item_bias.weight.detach().cpu().numpy().reshape(-1).copy()
                )

        self.is_fitted = True
        return self

    def predict(self) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        pred = self.U @ self.V.T
        if self.biased:
            pred += self._global_mean + self._b_user[:, None] + self._b_item[None, :]
        return pred

    def predict_entries(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        pred = np.einsum("ij,ij->i", self.U[rows], self.V[cols])
        if self.biased:
            pred += self._global_mean + self._b_user[rows] + self._b_item[cols]
        return pred
