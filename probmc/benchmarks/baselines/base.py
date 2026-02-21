"""
Base class for baseline methods.

All baseline implementations must inherit from Baseline.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class Baseline(ABC):
    """
    Abstract base class for baseline matrix completion methods.

    All baseline methods must implement:
    - fit(X, M): Train the model
    - predict(X, M): Make predictions
    - method_name: Property returning the method name

    Optionally, probabilistic baselines may override:
    - supports_uq(): Return True to indicate UQ capability
    - get_variance(M): Return per-entry variance estimates
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize baseline method."""
        self.is_fitted = False
        self.params = kwargs

    @abstractmethod
    def fit(self, X: np.ndarray, M: np.ndarray) -> "Baseline":
        """
        Fit the baseline model.

        Args:
            X: Data matrix (may contain missing values, but typically pre-filled)
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Self for chaining
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray, M: np.ndarray, **kwargs: Any) -> np.ndarray:
        """
        Predict missing values.

        Args:
            X: Input matrix (same as used in fit, or test matrix)
            M: Binary mask (1 = observed, 0 = missing to predict)

        Returns:
            Predicted matrix with same shape as X

        Note:
            Subclasses may accept additional keyword arguments (e.g. eval_mask)
            for optimization when only predictions on specific entries are needed.
        """
        pass

    @property
    @abstractmethod
    def method_name(self) -> str:
        """
        Return the method name.

        Returns:
            Method name string
        """
        pass

    def supports_uq(self) -> bool:
        """
        Whether this baseline can produce variance estimates for UQ.

        Override in probabilistic baselines (e.g. PMF, BPMF) that can
        provide uncertainty quantification through variance estimates.

        Returns:
            True if get_variance() will return meaningful estimates.
        """
        return False

    def get_variance(self, M: np.ndarray) -> Optional[np.ndarray]:
        """
        Get per-entry variance estimates (optional, for UQ-capable baselines).

        Only meaningful when supports_uq() returns True.  Override in
        probabilistic baselines to provide uncertainty estimates.

        Args:
            M: Binary mask (1 = observed, 0 = missing)

        Returns:
            Variance matrix with same shape as predictions, or None if
            this baseline does not support UQ.
        """
        return None

