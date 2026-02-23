"""
Structure learners for deterministic relationships.

Each learner is self-contained: it initializes its own latent factors,
fits its model, and stores all state needed for prediction.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from cmfrec import CMF
from sklearn.linear_model import LinearRegression

from probmc.core.propensity import estimate_propensities
from probmc.core.utils import (
    initialize_latent_factors,
    validate_inputs,
)


class StructureLearner:
    """
    Base class for structure learners.

    Learns deterministic relationships f(X, M) ~= X_ij.

    Supported methods:
    - linear: OLS regression on SVD latent factors
    - als: Alternating Least Squares matrix factorization
    - ips_linear: IPS-weighted OLS on SVD latent factors (MNAR-aware)
    """

    def __init__(self, method: str = "linear", **kwargs: Any) -> None:
        self.method = method
        self.params = kwargs
        self.is_fitted = False

    @staticmethod
    def create(method: str, **kwargs: Any) -> "StructureLearner":
        """
        Factory method to create appropriate structure learner.

        Args:
            method: Method name ('linear', 'als', 'ips_linear')
            **kwargs: Additional parameters for the learner

        Returns:
            Appropriate StructureLearner instance
        """
        learner_map = {
            "linear": LinearStructureLearner,
            "als": ALSStructureLearner,
            "ips_linear": IPSLinearStructureLearner,
        }

        if method not in learner_map:
            raise ValueError(
                f"Unknown method: {method}. Must be one of {list(learner_map.keys())}"
            )

        return learner_map[method](**kwargs)

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        rank: int,
        random_state: Optional[int] = None,
    ) -> "StructureLearner":
        """
        Fit a structure learner.

        Args:
            X: Input matrix
            M: Binary mask
            rank: Rank for latent factor decomposition
            random_state: Random seed for reproducibility

        Returns:
            Self for chaining
        """
        raise NotImplementedError

    def predict(self) -> np.ndarray:
        """
        Predict structured patterns for all entries.

        Returns:
            Predicted structured patterns
        """
        raise NotImplementedError


class LinearStructureLearner(StructureLearner):
    """OLS linear regression on SVD latent factors."""

    def __init__(self, closed_form: bool = True, **kwargs: Any) -> None:
        super().__init__(method="linear", closed_form=closed_form, **kwargs)
        self.closed_form = closed_form
        self.model: Optional[Any] = None
        self.U: Optional[np.ndarray] = None
        self.V: Optional[np.ndarray] = None

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        rank: int,
        random_state: Optional[int] = None,
    ) -> "LinearStructureLearner":
        validate_inputs(X, M)

        self.U, self.V = initialize_latent_factors(X, M, rank, random_state)

        row_idx, col_idx = np.where(M == 1)
        features = np.column_stack([self.U[row_idx], self.V[col_idx]])
        targets = X[row_idx, col_idx]

        params = {
            k: v
            for k, v in self.params.items()
            if k not in ("normalize", "closed_form")
        }
        self.model = LinearRegression(**params)
        self.model.fit(features, targets)

        self.is_fitted = True
        return self

    def predict(self) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")
        assert self.U is not None and self.V is not None

        rank = self.U.shape[1]

        if self.closed_form:
            coef = self.model.coef_
            coef_u = coef[:rank]
            coef_v = coef[rank : 2 * rank]
            a = self.U @ coef_u
            b = self.V @ coef_v
            return np.add.outer(a, b) + self.model.intercept_
        else:
            n_rows, n_cols = self.U.shape[0], self.V.shape[0]
            U_expanded = np.repeat(self.U, n_cols, axis=0)
            V_expanded = np.tile(self.V, (n_rows, 1))
            features = np.column_stack([U_expanded, V_expanded])
            predictions = self.model.predict(features)
            return predictions.reshape(n_rows, n_cols)


class ALSStructureLearner(StructureLearner):
    """
    Alternating Least Squares matrix factorization via cmfrec.

    Delegates to cmfrec's optimized C/BLAS backend, then extracts
    latent factors U, V and bias terms for downstream use.
    Predictions are: X_hat[i,j] = mu + b_u[i] + b_i[j] + U[i] @ V[j].
    """

    def __init__(
        self,
        n_iter: int = 15,
        lambda_reg: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(method="als", n_iter=n_iter, lambda_reg=lambda_reg, **kwargs)
        self.n_iter = n_iter
        self.lambda_reg = lambda_reg
        self.U: Optional[np.ndarray] = None
        self.V: Optional[np.ndarray] = None
        self.b_user: Optional[np.ndarray] = None
        self.b_item: Optional[np.ndarray] = None
        self.mu: float = 0.0

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        rank: int,
        random_state: Optional[int] = None,
    ) -> "ALSStructureLearner":
        validate_inputs(X, M)

        obs_rows, obs_cols = np.where(M == 1)
        ratings = pd.DataFrame({
            "UserId": obs_rows,
            "ItemId": obs_cols,
            "Rating": X[obs_rows, obs_cols].astype(np.float64),
        })

        n_rows, n_cols = X.shape

        cmf = CMF(
            k=rank,
            k_main=0,
            k_user=0,
            k_item=0,
            lambda_=self.lambda_reg,
            maxiter=self.n_iter,
            random_state=random_state if random_state is not None else 42,
            verbose=False,
        )
        cmf.fit(ratings)

        self.mu = float(cmf.glob_mean_)

        # cmfrec only stores factors for users/items present in the data;
        # map them back to the original row/column indices so that
        # predict() always returns a matrix of shape (n_rows, n_cols).
        self.U = np.zeros((n_rows, rank), dtype=np.float64)
        self.V = np.zeros((n_cols, rank), dtype=np.float64)
        self.b_user = np.zeros(n_rows, dtype=np.float64)
        self.b_item = np.zeros(n_cols, dtype=np.float64)

        unique_users = np.unique(obs_rows)
        unique_items = np.unique(obs_cols)
        for i, uid in enumerate(unique_users):
            self.U[uid] = cmf.A_[i]
            self.b_user[uid] = cmf.user_bias_[i]
        for i, iid in enumerate(unique_items):
            self.V[iid] = cmf.B_[i]
            self.b_item[iid] = cmf.item_bias_[i]

        self.is_fitted = True
        return self

    def predict(self) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        assert self.U is not None and self.V is not None
        assert self.b_user is not None and self.b_item is not None

        return (
            self.mu
            + self.b_user[:, np.newaxis]
            + self.b_item[np.newaxis, :]
            + self.U @ self.V.T
        )


class IPSLinearStructureLearner(StructureLearner):
    """
    IPS-weighted OLS on SVD latent factors.

    Same two-stage approach as LinearStructureLearner (SVD init then
    regression), but the regression step uses IPS sample weights to
    debias the fit under MNAR.  Propensities are estimated internally
    from the observation mask M.

    Exposes ``propensity_weights_`` so the model layer can use them
    for weighted conformal calibration.
    """

    def __init__(
        self,
        closed_form: bool = True,
        propensity_method: str = "marginal_item",
        propensity_clip: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            method="ips_linear",
            closed_form=closed_form,
            propensity_method=propensity_method,
            propensity_clip=propensity_clip,
            **kwargs,
        )
        self.closed_form = closed_form
        self.propensity_method = propensity_method
        self.propensity_clip = propensity_clip
        self.model: Optional[Any] = None
        self.U: Optional[np.ndarray] = None
        self.V: Optional[np.ndarray] = None
        self.propensity_weights_: Optional[np.ndarray] = None

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        rank: int,
        random_state: Optional[int] = None,
    ) -> "IPSLinearStructureLearner":
        validate_inputs(X, M)

        self.propensity_weights_ = estimate_propensities(
            M, method=self.propensity_method, clip_min=self.propensity_clip
        )

        self.U, self.V = initialize_latent_factors(X, M, rank, random_state)

        row_idx, col_idx = np.where(M == 1)
        features = np.column_stack([self.U[row_idx], self.V[col_idx]])
        targets = X[row_idx, col_idx]
        sample_weights = self.propensity_weights_[row_idx, col_idx]

        params = {
            k: v
            for k, v in self.params.items()
            if k not in ("normalize", "closed_form", "propensity_method", "propensity_clip")
        }
        self.model = LinearRegression(**params)
        self.model.fit(features, targets, sample_weight=sample_weights)

        self.is_fitted = True
        return self

    def predict(self) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")
        assert self.U is not None and self.V is not None

        rank = self.U.shape[1]

        if self.closed_form:
            coef = self.model.coef_
            coef_u = coef[:rank]
            coef_v = coef[rank : 2 * rank]
            a = self.U @ coef_u
            b = self.V @ coef_v
            return np.add.outer(a, b) + self.model.intercept_
        else:
            n_rows, n_cols = self.U.shape[0], self.V.shape[0]
            U_expanded = np.repeat(self.U, n_cols, axis=0)
            V_expanded = np.tile(self.V, (n_rows, 1))
            features = np.column_stack([U_expanded, V_expanded])
            predictions = self.model.predict(features)
            return predictions.reshape(n_rows, n_cols)
