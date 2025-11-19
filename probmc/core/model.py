"""
Probabilistic Matrix Completion model.
"""

from typing import Any, Optional, Tuple

import numpy as np
from scipy.stats import norm

# Type checking imports
from probmc.core.residual import ResidualLearner
from probmc.core.structured import StructureLearner
from probmc.core.utils import (
    denormalize_matrix,
    initialize_latent_factors,
    normalize_matrix,
    validate_inputs,
)


class ProbabilisticMatrixCompletion:
    """
    Probabilistic Matrix Completion model.

    This model combines structured pattern learning with residual learning
    for matrix completion with uncertainty quantification using the two-layer approach:
    Var(X) = E[X²] - (E[X])²
    """

    def __init__(
        self,
        structure_method: Optional[str] = "linear",
        residual_method: Optional[str] = "als",
        rank: int = 10,
        structured_params: Optional[dict] = None,
        residual_params: Optional[dict] = None,
        normalize: bool = True,
        random_state: Optional[int] = None,
    ):
        """
        Initialize Probabilistic Matrix Completion model.

        Args:
            structure_method: Method for structure learning or None (uses identity)
            residual_method: Method for residual learning or None (uses identity)
            rank: Rank for matrix factorization
            structured_params: Parameters for structured learner
            residual_params: Parameters for residual learner
            normalize: Whether to normalize the data
            random_state: Random state for reproducibility
        """
        # Handle None methods by using identity learners
        if structure_method is None:
            structure_method = "identity"
        if residual_method is None:
            residual_method = "identity"

        self.structure_method = structure_method
        self.residual_method = residual_method
        self.rank = rank
        self.structured_params = structured_params or {}
        self.residual_params = residual_params or {}
        self.normalize = normalize
        self.normalization_params: Optional[dict[str, Any]] = None
        self.random_state = random_state

        # Initialize learners (two-layer approach)
        self.structure_learner_ex = self.get_structure_learner()
        self.residual_learner_ex = self.get_residual_learner()
        self.structure_learner_ex2 = self.get_structure_learner()
        self.residual_learner_ex2 = self.get_residual_learner()

        self.is_fitted = False
        self.is_variance_fitted = False  # Track if variance model is fitted

    def fit(
        self, X: np.ndarray, M: np.ndarray, fit_variance: bool = False
    ) -> "ProbabilisticMatrixCompletion":
        """
        Fit the first-moment model (E[X]) for predictions.

        This is the primary training method that trains the mean prediction model.
        For uncertainty quantification, call fit_variance() after this.

        Args:
            X: Input matrix
            M: Binary mask (1 for observed, 0 for missing)
            fit_variance: If True, also fit variance model
                (calls fit_variance internally)

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        # Normalize data if requested
        if self.normalize:
            X_norm, self.normalization_params = normalize_matrix(X)
        else:
            X_norm = X.copy()

        # Store normalized data for variance fitting
        self._X_norm = X_norm
        self._M = M

        # Initialize latent factors
        self.U, self.V = initialize_latent_factors(
            X_norm, M, self.rank, self.random_state
        )

        # Fit main model (E[X])
        self.structure_learner_ex.fit(X_norm, M, self.U, self.V)

        # Get structured predictions
        X_struct = self.structure_learner_ex.predict(self.U, self.V)

        # Compute residuals
        residuals = X_norm - X_struct

        # Fit residual learner
        self.residual_learner_ex.fit(residuals, M)

        # Set fitted flag
        self.is_fitted = True

        # Optionally fit variance model
        if fit_variance:
            self.fit_variance()

        return self

    def fit_variance(self) -> "ProbabilisticMatrixCompletion":
        """
        Fit the second-moment model (E[X²]) for variance estimation.

        This method must be called AFTER fit() to enable uncertainty quantification.
        It trains a separate model on squared values to compute variance via:
        Var(X) = E[X²] - (E[X])²

        Returns:
            Self for chaining

        Raises:
            ValueError: If fit() has not been called first
        """
        if not self.is_fitted:
            raise ValueError("Must call fit() before fit_variance()")

        # Use stored normalized data
        X_norm = self._X_norm
        M = self._M

        # Compute X² for variance estimation
        X2 = X_norm**2

        # Fit E[X²] model for variance estimation
        self.structure_learner_ex2.fit(X2, M, self.U, self.V)
        X2_struct = self.structure_learner_ex2.predict(self.U, self.V)
        residuals_ex2 = X2 - X2_struct
        self.residual_learner_ex2.fit(residuals_ex2, M)

        # Set variance fitted flag
        self.is_variance_fitted = True

        return self

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Input matrix
            M: Binary mask

        Returns:
            Predicted matrix values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        validate_inputs(X, M)

        # Get structured predictions
        assert self.U is not None and self.V is not None
        X_struct = self.structure_learner_ex.predict(self.U, self.V)

        # Get residual predictions
        X_residual = self.residual_learner_ex.predict(M)

        # Combine predictions
        X_pred = X_struct + X_residual

        # Denormalize if needed
        if self.normalize and self.normalization_params is not None:
            X_pred = denormalize_matrix(X_pred, self.normalization_params)

        return X_pred

    def fill(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Fill missing values with predictions while preserving original values.

        This method only requires fit() to have been called, not fit_variance().

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Matrix with missing values filled with predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before filling")

        validate_inputs(X, M)

        # Get predictions
        X_pred = self.predict(X, M)

        # Create result: original values where observed, predictions where missing
        X_filled = X.copy()
        X_filled[M == 0] = X_pred[M == 0]  # Fill only missing values

        return X_filled

    def predict_with_variance(
        self, X: np.ndarray, M: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty quantification.

        Convenience method that combines predict() and get_variance().
        Requires both fit() and fit_variance() to have been called.

        Args:
            X: Input matrix
            M: Binary mask

        Returns:
            Tuple of (predictions, variance)

        Raises:
            ValueError: If fit_variance() has not been called
        """
        X_pred = self.predict(X, M)
        X_var = self.get_variance(M)
        return X_pred, X_var

    def get_variance(self, M: np.ndarray) -> np.ndarray:
        """
        Get variance estimates for predictions using two-layer approach.

        Args:
            M: Binary mask

        Returns:
            Variance estimates

        Raises:
            ValueError: If fit_variance() has not been called
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting variance")

        if not self.is_variance_fitted:
            raise ValueError(
                "Must call fit_variance() before getting variance estimates"
            )

        assert self.U is not None and self.V is not None

        # Predict E[X] using variance models
        X_struct_ex = self.structure_learner_ex.predict(self.U, self.V)
        X_residual_ex = self.residual_learner_ex.predict(M)
        E_X = X_struct_ex + X_residual_ex

        # Predict E[X²] using variance models
        X_struct_ex2 = self.structure_learner_ex2.predict(self.U, self.V)
        X_residual_ex2 = self.residual_learner_ex2.predict(M)
        E_X2 = X_struct_ex2 + X_residual_ex2

        # Compute variance: Var(X) = E[X²] - (E[X])²
        variance = E_X2 - (E_X**2)

        # Ensure non-negative variance
        variance = np.maximum(variance, 1e-8)

        # Denormalize variance if needed
        if self.normalize and self.normalization_params is not None:
            # Variance scales with the square of the scaling factor
            if self.normalization_params["method"] == "standard":
                variance *= self.normalization_params["std"] ** 2
            elif self.normalization_params["method"] == "minmax":
                scale = (
                    self.normalization_params["max"] - self.normalization_params["min"]
                )
                variance *= scale**2

        return variance

    def get_confidence_interval(
        self, X: np.ndarray, M: np.ndarray, confidence_level: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict confidence intervals.

        Requires both fit() and fit_variance() to have been called.

        Args:
            X: Input matrix
            M: Binary mask
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound)

        Raises:
            ValueError: If fit_variance() has not been called
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        if not self.is_variance_fitted:
            raise ValueError(
                "Must call fit_variance() before computing confidence intervals"
            )

        X_pred = self.predict(X, M)
        variance = self.get_variance(M)

        z_score = norm.ppf((1 + confidence_level) / 2)

        std_dev = np.sqrt(variance)
        lower_bound = X_pred - z_score * std_dev
        upper_bound = X_pred + z_score * std_dev

        return lower_bound, upper_bound

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance from structure learner.

        Returns:
            Feature importance array or None
        """
        if not self.is_fitted:
            return None

        return self.structure_learner_ex.get_feature_importance()

    def get_structure_learner(self) -> "StructureLearner":
        """
        Get structure learner based on method.

        Returns:
            Structure learner
        """
        from probmc.core.structured import IdentityStructureLearner, StructureLearner

        # Handle identity learner (for ablation)
        if self.structure_method == "identity":
            return IdentityStructureLearner()

        method_params = self.structured_params.get(self.structure_method, {})
        return StructureLearner.create(method=self.structure_method, **method_params)

    def get_residual_learner(self) -> "ResidualLearner":
        """
        Get residual learner based on method.

        Returns:
            Residual learner
        """
        from probmc.core.residual import (
            ALSResidualLearner,
            BPMFResidualLearner,
            IdentityResidualLearner,
            PMFResidualLearner,
            SVDResidualLearner,
        )

        # Handle identity learner (for ablation)
        if self.residual_method == "identity":
            return IdentityResidualLearner()

        learner_map = {
            "als": ALSResidualLearner,  # Revert to custom explicit ALS by default
            "svd": SVDResidualLearner,
            "pmf": PMFResidualLearner,
            "bpmf": BPMFResidualLearner,
        }

        if self.residual_method not in learner_map:
            raise ValueError(f"Unknown residual method: {self.residual_method}")

        learner_class = learner_map[self.residual_method]
        return learner_class(rank=self.rank, **self.residual_params)

    def save(self, path: str) -> None:
        """
        Save the trained model to a pickle file.

        Args:
            path: Path to save the model
        """
        import pickle

        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")

        model_state = {
            "structure_method": self.structure_method,
            "residual_method": self.residual_method,
            "rank": self.rank,
            "structured_params": self.structured_params,
            "residual_params": self.residual_params,
            "normalize": self.normalize,
            "normalization_params": self.normalization_params,
            "random_state": self.random_state,
            "structure_learner_ex": self.structure_learner_ex,
            "residual_learner_ex": self.residual_learner_ex,
            "structure_learner_ex2": self.structure_learner_ex2,
            "residual_learner_ex2": self.residual_learner_ex2,
            "latent_factors": (self.U, self.V),
            "is_fitted": self.is_fitted,
            "is_variance_fitted": self.is_variance_fitted,
        }

        with open(path, "wb") as f:
            pickle.dump(model_state, f)

    @classmethod
    def load(cls, path: str) -> "ProbabilisticMatrixCompletion":
        """
        Load a trained model from a pickle file.

        Args:
            path: Path to load the model from

        Returns:
            Loaded ProbabilisticMatrixCompletion model
        """
        import pickle

        with open(path, "rb") as f:
            model_state = pickle.load(f)

        # Create new instance
        model = cls(
            structure_method=model_state["structure_method"],
            residual_method=model_state["residual_method"],
            rank=model_state["rank"],
            structured_params=model_state["structured_params"],
            residual_params=model_state["residual_params"],
            normalize=model_state["normalize"],
            random_state=model_state["random_state"],
        )

        # Restore state
        model.normalization_params = model_state["normalization_params"]
        model.structure_learner_ex = model_state["structure_learner_ex"]
        model.residual_learner_ex = model_state["residual_learner_ex"]
        model.structure_learner_ex2 = model_state["structure_learner_ex2"]
        model.residual_learner_ex2 = model_state["residual_learner_ex2"]
        model.U, model.V = model_state["latent_factors"]
        model.is_fitted = model_state["is_fitted"]
        model.is_variance_fitted = model_state.get(
            "is_variance_fitted", False
        )  # Backward compatible

        return model
