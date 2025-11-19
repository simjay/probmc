"""
SoftImpute baseline implementation.

Wrapper around fancyimpute library's SoftImpute algorithm.
Reference: Mazumder et al., "Spectral Regularization Algorithms for
Learning Large Incomplete Matrices", JMLR 2010
"""

from typing import Any, Dict

import numpy as np

try:
    from fancyimpute import SoftImpute as FancyImpute

    SOFTIMPUTE_AVAILABLE = True
except ImportError:
    SOFTIMPUTE_AVAILABLE = False


class SoftImputeBaseline:
    """
    SoftImpute algorithm for matrix completion.

    Iterative soft-thresholded SVD that approximates nuclear norm minimization.

    Category: Rank-based (Convex)
    Citation: Mazumder et al., JMLR 2010

    Example:
        model = SoftImputeBaseline(rank=10)
        model.fit(X, M)
        X_pred = model.predict(X, M)
    """

    metadata = {
        "category": "rank_based",
        "subcategory": "convex",
        "paradigm": "optimization",
        "year": 2010,
        "citation": "Mazumder et al., JMLR 2010",
        "description": "Iterative soft-thresholded SVD (Nuclear Norm Minimization)",
    }

    def __init__(self, rank: int = 10, max_iters: int = 100, **kwargs):
        """
        Initialize SoftImpute.

        Args:
            rank: Maximum rank for approximation
            max_iters: Maximum iterations
            **kwargs: Additional arguments passed to fancyimpute.SoftImpute

        Raises:
            ImportError: If fancyimpute is not installed
        """
        if not SOFTIMPUTE_AVAILABLE:
            raise ImportError(
                "SoftImpute requires fancyimpute library.\n"
                "Install with: pip install probmc[baselines]\n"
                "Or: pip install fancyimpute"
            )

        self.rank = rank
        self.max_iters = max_iters
        self.model = FancyImpute(
            shrinkage_value=None,  # Auto-tune
            convergence_threshold=0.001,
            max_iters=max_iters,
            max_rank=rank,
            **kwargs,
        )
        self.X_completed = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> None:
        """
        Fit SoftImpute on observed data.

        Args:
            X: Data matrix with NaN for missing values
            M: Mask (1 = observed, 0 = missing)
        """
        # Convert to fancyimpute format (NaN for missing)
        X_masked = X.copy()
        X_masked[M == 0] = np.nan

        # Fit and transform
        self.X_completed = self.model.fit_transform(X_masked)

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Return completed matrix.

        Args:
            X: Original data matrix (not used, for interface consistency)
            M: Mask (not used, for interface consistency)

        Returns:
            Completed matrix
        """
        if self.X_completed is None:
            raise ValueError("Must call fit() before predict()")

        return self.X_completed

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {"rank": self.rank, "max_iters": self.max_iters}
