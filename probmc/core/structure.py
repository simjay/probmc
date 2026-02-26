"""
Structure learners for deterministic relationships.

Each learner is self-contained: it initializes its own latent factors,
fits its model, and stores all state needed for prediction.
"""

from typing import Any, Optional

import numpy as np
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
            method: Method name ('linear', 'ips_linear')
            **kwargs: Additional parameters for the learner

        Returns:
            Appropriate StructureLearner instance
        """
        learner_map = {
            "linear": LinearStructureLearner,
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


class IPSLinearStructureLearner(StructureLearner):
    """
    IPS-weighted structure learner on SVD latent factors.

    Integrates IPS debiasing throughout the full pipeline:
    1. **SVD initialisation** – observed values are reweighted by
       self-normalised IPS weights before truncated SVD so that the
       latent factors approximate the population matrix, not the
       biased observation distribution.
    2. **Regression** – OLS is fitted with IPS sample weights,
       giving an unbiased estimate of the structured pattern.

    Propensities are estimated internally from the observation mask M.
    Exposes ``propensity_weights_`` so the model layer can use them
    for weighted conformal calibration.
    """

    def __init__(
        self,
        closed_form: bool = True,
        propensity_clip: float = 0.01,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            method="ips_linear",
            closed_form=closed_form,
            propensity_clip=propensity_clip,
            **kwargs,
        )
        self.closed_form = closed_form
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
            M, clip_min=self.propensity_clip
        )

        self.U, self.V = initialize_latent_factors(
            X, M, rank, random_state, sample_weights=self.propensity_weights_
        )

        row_idx, col_idx = np.where(M == 1)
        features = np.column_stack([self.U[row_idx], self.V[col_idx]])
        targets = X[row_idx, col_idx]
        sample_weights = self.propensity_weights_[row_idx, col_idx]

        params = {
            k: v
            for k, v in self.params.items()
            if k not in ("normalize", "closed_form", "propensity_clip")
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
