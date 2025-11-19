"""
Structured pattern learner for deterministic relationships.
"""

from typing import Any, Dict, Optional

import numpy as np

from probmc.core.utils import validate_inputs
from probmc.datasets.missingness import get_observed_indices


class StructureLearner:
    """
    Learns deterministic relationships f(U_i, V_j) ≈ X_ij.

    Supports multiple regression methods:
    - linear: Linear regression
    - lightgbm: LightGBM
    - xgboost: XGBoost
    - rf: Random forest
    """

    def __init__(self, method: str = "linear", **kwargs: Any) -> None:
        """
        Initialize structured pattern learner.

        Args:
            method: Regression method ('linear', 'lightgbm', 'xgboost', 'rf')
            **kwargs: Additional parameters for the regression model
        """
        self.method = method
        self.model: Optional[Any] = None
        self.params = kwargs
        self.is_fitted = False

    @staticmethod
    def create(method: str, **kwargs: Any) -> "StructureLearner":
        """
        Factory method to create appropriate structured learner.

        Args:
            method: Method name ('linear', 'lightgbm', 'xgboost', 'rf')
            **kwargs: Additional parameters for the learner

        Returns:
            Appropriate StructureLearner instance
        """
        learner_map = {
            "linear": LinearStructuredLearner,
            "lightgbm": LightGBMStructuredLearner,
            "xgboost": XGBoostStructuredLearner,
            "rf": RandomForestStructuredLearner,
        }

        if method not in learner_map:
            raise ValueError(
                f"Unknown method: {method}. Must be one of {list(learner_map.keys())}"
            )

        learner_class = learner_map[method]
        return learner_class(**kwargs)

    def fit(
        self, X: np.ndarray, M: np.ndarray, U: np.ndarray, V: np.ndarray
    ) -> "StructureLearner":
        """
        Fit a structured pattern learner.

        Args:
            X: Input matrix
            M: Binary mask
            U: Row latent factors
            V: Column latent factors

        Returns:
            Self for chaining
        """
        raise NotImplementedError

    def predict(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Predict structured patterns for all entries.

        Args:
            U: Row latent factors
            V: Column latent factors

        Returns:
            Predicted structured patterns
        """
        raise NotImplementedError

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance if available.

        Returns:
            Feature importance array or None
        """
        raise NotImplementedError


class LinearStructuredLearner(StructureLearner):
    """Linear regression for structured patterns."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(method="linear", **kwargs)
        self.model: Optional[Any] = None

    def fit(
        self, X: np.ndarray, M: np.ndarray, U: np.ndarray, V: np.ndarray
    ) -> "LinearStructuredLearner":
        """
        Fit the linear structured pattern learner.

        Args:
            X: Input matrix
            M: Binary mask
            U: Row latent factors
            V: Column latent factors

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        # Get observed indices
        row_idx, col_idx = get_observed_indices(M)

        # Create features: concatenate U_i and V_j
        features = np.column_stack([U[row_idx], V[col_idx]])
        targets = X[row_idx, col_idx]

        # Import the module
        from sklearn.linear_model import LinearRegression  # type: ignore

        # Initialize and fit model
        self.model = LinearRegression(**self.params)
        self.model.fit(features, targets)
        self.is_fitted = True

        return self

    def predict(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Predict structured patterns for all entries.

        Args:
            U: Row latent factors
            V: Column latent factors

        Returns:
            Predicted structured patterns
        """
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")

        # Create all feature combinations
        n_rows, n_cols = U.shape[0], V.shape[0]
        U_expanded = np.repeat(U, n_cols, axis=0)
        V_expanded = np.tile(V, (n_rows, 1))
        features = np.column_stack([U_expanded, V_expanded])

        # Make predictions
        predictions = self.model.predict(features)

        # Reshape to matrix
        return predictions.reshape(n_rows, n_cols)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance if available.

        Returns:
            Feature importance array or None
        """
        if not self.is_fitted or self.model is None:
            return None

        if hasattr(self.model, "coef_"):
            return np.abs(self.model.coef_)
        else:
            return None


class LightGBMStructuredLearner(StructureLearner):
    """LightGBM for structured patterns."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(method="lightgbm", **kwargs)
        self.model: Optional[Any] = None

    def fit(
        self, X: np.ndarray, M: np.ndarray, U: np.ndarray, V: np.ndarray
    ) -> "LightGBMStructuredLearner":
        """
        Fit the LightGBM structured pattern learner.

        Args:
            X: Input matrix
            M: Binary mask
            U: Row latent factors
            V: Column latent factors

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        # Get observed indices
        row_idx, col_idx = get_observed_indices(M)

        # Create features: concatenate U_i and V_j
        features = np.column_stack([U[row_idx], V[col_idx]])
        targets = X[row_idx, col_idx]

        # Import the module
        import lightgbm as lgb  # type: ignore

        # Initialize and fit model
        default_params = {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "random_state": 42,
        }
        params = {**default_params, **self.params}
        reg = lgb.LGBMRegressor(**params)
        reg.fit(features, targets)
        self.model = reg
        self.is_fitted = True

        return self

    def predict(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Predict structured patterns for all entries.

        Args:
            U: Row latent factors
            V: Column latent factors

        Returns:
            Predicted structured patterns
        """
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")

        # Create all feature combinations
        n_rows, n_cols = U.shape[0], V.shape[0]
        U_expanded = np.repeat(U, n_cols, axis=0)
        V_expanded = np.tile(V, (n_rows, 1))
        features = np.column_stack([U_expanded, V_expanded])

        # Make predictions
        predictions = self.model.predict(features)

        # Reshape to matrix
        return predictions.reshape(n_rows, n_cols)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance if available.

        Returns:
            Feature importance array or None
        """
        if not self.is_fitted or self.model is None:
            return None

        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        else:
            return None


class XGBoostStructuredLearner(StructureLearner):
    """XGBoost for structured patterns."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(method="xgboost", **kwargs)
        self.model: Optional[Any] = None

    def fit(
        self, X: np.ndarray, M: np.ndarray, U: np.ndarray, V: np.ndarray
    ) -> "XGBoostStructuredLearner":
        """
        Fit the XGBoost structured pattern learner.

        Args:
            X: Input matrix
            M: Binary mask
            U: Row latent factors
            V: Column latent factors

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        # Get observed indices
        row_idx, col_idx = get_observed_indices(M)

        # Create features: concatenate U_i and V_j
        features = np.column_stack([U[row_idx], V[col_idx]])
        targets = X[row_idx, col_idx]

        # Import the module
        import xgboost as xgb  # type: ignore

        # Initialize and fit model
        default_params = {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        }
        params = {**default_params, **self.params}
        reg = xgb.XGBRegressor(**params)
        reg.fit(features, targets)
        self.model = reg
        self.is_fitted = True

        return self

    def predict(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Predict structured patterns for all entries.

        Args:
            U: Row latent factors
            V: Column latent factors

        Returns:
            Predicted structured patterns
        """
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")

        # Create all feature combinations
        n_rows, n_cols = U.shape[0], V.shape[0]
        U_expanded = np.repeat(U, n_cols, axis=0)
        V_expanded = np.tile(V, (n_rows, 1))
        features = np.column_stack([U_expanded, V_expanded])

        # Make predictions
        predictions = self.model.predict(features)

        # Reshape to matrix
        return predictions.reshape(n_rows, n_cols)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance if available.

        Returns:
            Feature importance array or None
        """
        if not self.is_fitted or self.model is None:
            return None

        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        else:
            return None


class RandomForestStructuredLearner(StructureLearner):
    """Random forest for structured patterns."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(method="rf", **kwargs)
        self.model: Optional[Any] = None

    def fit(
        self, X: np.ndarray, M: np.ndarray, U: np.ndarray, V: np.ndarray
    ) -> "RandomForestStructuredLearner":
        """
        Fit the random forest structured pattern learner.

        Args:
            X: Input matrix
            M: Binary mask
            U: Row latent factors
            V: Column latent factors

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        # Get observed indices
        row_idx, col_idx = get_observed_indices(M)

        # Create features: concatenate U_i and V_j
        features = np.column_stack([U[row_idx], V[col_idx]])
        targets = X[row_idx, col_idx]

        # Import the module
        from sklearn.ensemble import RandomForestRegressor  # type: ignore

        # Initialize and fit model
        default_params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
        params = {**default_params, **self.params}
        reg = RandomForestRegressor(**params)
        reg.fit(features, targets)
        self.model = reg
        self.is_fitted = True

        return self

    def predict(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Predict structured patterns for all entries.

        Args:
            U: Row latent factors
            V: Column latent factors

        Returns:
            Predicted structured patterns
        """
        if not self.is_fitted or self.model is None:
            raise ValueError("Model must be fitted before prediction")

        # Create all feature combinations
        n_rows, n_cols = U.shape[0], V.shape[0]
        U_expanded = np.repeat(U, n_cols, axis=0)
        V_expanded = np.tile(V, (n_rows, 1))
        features = np.column_stack([U_expanded, V_expanded])

        # Make predictions
        predictions = self.model.predict(features)

        # Reshape to matrix
        return predictions.reshape(n_rows, n_cols)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance if available.

        Returns:
            Feature importance array or None
        """
        if not self.is_fitted or self.model is None:
            return None
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        else:
            return None


class IdentityStructureLearner(StructureLearner):
    """
    Identity learner that contributes zero structure.

    Used for ablation studies to test residual-only models.
    Returns zeros for all predictions - no structure contribution.
    """

    def fit(
        self, X: np.ndarray, M: np.ndarray, U: np.ndarray, V: np.ndarray
    ) -> "IdentityStructureLearner":
        """
        Store dimensions only, no actual training.

        Args:
            X: Input matrix
            M: Mask matrix
            U: User factors (ignored)
            V: Item factors (ignored)
        """
        self.n_rows, self.n_cols = X.shape
        self.is_fitted = True
        return self

    def predict(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Return zeros - no structure contribution.

        Args:
            U: User factors (used to determine output shape)
            V: Item factors (used to determine output shape)

        Returns:
            Zero matrix matching U @ V.T shape
        """
        return np.zeros((U.shape[0], V.shape[0]), dtype=float)

    def get_feature_importance(self) -> Dict[str, float]:
        """
        No features used.

        Returns:
            Empty dictionary
        """
        return {}
