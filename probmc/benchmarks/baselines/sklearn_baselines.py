"""
Scikit-learn based baseline implementations for matrix completion.

This module provides baseline methods using scikit-learn for comparison
against ProbMC performance.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaselineMethod(ABC):
    """Abstract base class for baseline methods."""

    def __init__(self, **kwargs):
        """Initialize baseline method."""
        self.model = None
        self.is_fitted = False
        self.params = kwargs

    @abstractmethod
    def fit(self, X: np.ndarray, M: np.ndarray) -> "BaselineMethod":
        """Fit the baseline method to the data."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Make predictions for the matrix."""
        pass

    def fit_predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Fit and predict in one step."""
        self.fit(X, M)
        return self.predict(X, M)


class MeanImputationBaseline(BaselineMethod):
    """
    Mean imputation baseline - fill missing values with mean of observed values.

    This is the simplest possible baseline for matrix completion.
    """

    def __init__(self, **kwargs):
        """Initialize mean imputation baseline."""
        super().__init__(**kwargs)
        self.mean_value = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "MeanImputationBaseline":
        """
        Fit the mean imputation baseline.

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Self for chaining
        """
        # Calculate mean of observed values
        observed_values = X[M == 1]
        self.mean_value = np.mean(observed_values)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Make predictions using mean imputation.

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Completed matrix
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Create prediction matrix
        X_pred = X.copy()

        # Fill missing values with mean
        X_pred[M == 0] = self.mean_value

        return X_pred


class SVDBaseline(BaselineMethod):
    """
    SVD-based matrix completion baseline.

    Uses truncated SVD to complete the matrix by finding the best
    low-rank approximation of the observed entries.
    """

    def __init__(self, n_components: int = 10, **kwargs):
        """
        Initialize SVD baseline.

        Args:
            n_components: Number of components for SVD
        """
        super().__init__(**kwargs)
        self.n_components = n_components
        self.svd_model = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "SVDBaseline":
        """
        Fit the SVD baseline using iterative matrix completion.

        Uses mean imputation as initialization, then iteratively refines
        using SVD decomposition. This properly handles missing values.

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Self for chaining
        """
        try:
            from sklearn.decomposition import TruncatedSVD
        except ImportError:
            raise ImportError(
                "scikit-learn is required for SVD baseline. "
                "Install with: pip install scikit-learn"
            )

        # Initialize with mean imputation (proper handling of missing values)
        mean_value = np.mean(X[M == 1])
        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        # Iterative refinement: update missing values using SVD reconstruction
        # This is a simple version of SoftImpute
        max_iters = 10
        tol = 1e-4

        for iteration in range(max_iters):
            # Fit SVD on current filled matrix
            self.svd_model = TruncatedSVD(
                n_components=self.n_components, random_state=42
            )
            self.svd_model.fit(X_filled)

            # Reconstruct
            X_reconstructed = self.svd_model.inverse_transform(
                self.svd_model.transform(X_filled)
            )

            # Update only missing entries (keep observed entries fixed)
            X_old = X_filled.copy()
            X_filled[M == 0] = X_reconstructed[M == 0]

            # Check convergence
            if np.linalg.norm(X_filled - X_old) < tol:
                break

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Make predictions using SVD.

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Completed matrix
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Initialize missing values with mean (consistent with fit)
        mean_value = np.mean(X[M == 1]) if np.any(M == 1) else 0.0
        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        # Transform and inverse transform to get low-rank approximation
        X_transformed = self.svd_model.transform(X_filled)
        X_pred = self.svd_model.inverse_transform(X_transformed)

        # Keep observed values as they were (only for entries in M)
        X_pred[M == 1] = X[M == 1]

        return X_pred


class NMFBaseline(BaselineMethod):
    """
    Non-negative Matrix Factorization baseline.

    Uses NMF to complete the matrix by finding non-negative factors
    that approximate the observed entries.
    """

    def __init__(self, n_components: int = 10, **kwargs):
        """
        Initialize NMF baseline.

        Args:
            n_components: Number of components for NMF
        """
        super().__init__(**kwargs)
        self.n_components = n_components
        self.nmf_model = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "NMFBaseline":
        """
        Fit the NMF baseline.

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Self for chaining
        """
        try:
            from sklearn.decomposition import NMF
        except ImportError:
            raise ImportError(
                "scikit-learn is required for NMF baseline. "
                "Install with: pip install scikit-learn"
            )

        # Initialize with mean imputation (proper handling of missing values)
        mean_value = np.mean(X[M == 1])
        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        # Ensure non-negative values for NMF
        X_filled = np.maximum(X_filled, 0)

        # Iterative refinement: update missing values using NMF reconstruction
        max_iters = 10
        tol = 1e-4

        for iteration in range(max_iters):
            # Fit NMF on current filled matrix
            self.nmf_model = NMF(
                n_components=self.n_components,
                random_state=42,
                max_iter=200,
                init="random",
            )
            self.nmf_model.fit(X_filled)

            # Reconstruct
            X_reconstructed = self.nmf_model.inverse_transform(
                self.nmf_model.transform(X_filled)
            )

            # Ensure non-negative
            X_reconstructed = np.maximum(X_reconstructed, 0)

            # Update only missing entries (keep observed entries fixed)
            X_old = X_filled.copy()
            X_filled[M == 0] = X_reconstructed[M == 0]

            # Check convergence
            if np.linalg.norm(X_filled - X_old) < tol:
                break

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        """
        Make predictions using NMF.

        Args:
            X: Input matrix with missing values
            M: Binary mask (1 for observed, 0 for missing)

        Returns:
            Completed matrix
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Initialize missing values with mean (consistent with fit)
        mean_value = np.mean(X[M == 1]) if np.any(M == 1) else 0.0
        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        # Ensure non-negative values for NMF
        X_filled = np.maximum(X_filled, 0)

        # Transform and inverse transform to get NMF approximation
        X_transformed = self.nmf_model.transform(X_filled)
        X_pred = self.nmf_model.inverse_transform(X_transformed)

        # Ensure non-negative
        X_pred = np.maximum(X_pred, 0)

        # Keep observed values as they were (only for entries in M)
        X_pred[M == 1] = X[M == 1]

        return X_pred


def get_baseline_method(method_name: str, **kwargs) -> BaselineMethod:
    """
    Get a baseline method by name.

    Args:
        method_name: Name of the baseline method
        **kwargs: Additional parameters for the method

    Returns:
        Baseline method instance
    """
    method_map = {
        "mean_imputation": MeanImputationBaseline,
        "svd": SVDBaseline,
        "nmf": NMFBaseline,
    }

    if method_name not in method_map:
        raise ValueError(f"Unknown baseline method: {method_name}")

    return method_map[method_name](**kwargs)


def run_baseline_comparison(X: np.ndarray, M: np.ndarray, methods: list = None) -> dict:
    """
    Run multiple baseline methods and compare results.

    Args:
        X: Input matrix with missing values
        M: Binary mask (1 for observed, 0 for missing)
        methods: List of method names to run (default: all available)

    Returns:
        Dictionary with results for each method
    """
    if methods is None:
        methods = ["mean_imputation", "svd", "nmf"]

    results = {}

    for method_name in methods:
        try:
            baseline = get_baseline_method(method_name)
            X_pred = baseline.fit_predict(X, M)

            # Calculate basic metrics
            from probmc.evaluation.metrics import compute_mae, compute_rmse

            rmse = compute_rmse(X, X_pred, M)
            mae = compute_mae(X, X_pred, M)

            results[method_name] = {
                "predictions": X_pred,
                "rmse": rmse,
                "mae": mae,
                "success": True,
            }

        except Exception as e:
            results[method_name] = {"error": str(e), "success": False}

    return results


if __name__ == "__main__":
    # Test the baseline implementations
    import numpy as np

    from probmc.datasets.synthetic import generate_synthetic_data

    print("Testing baseline implementations...")

    # Generate test data
    X, M = generate_synthetic_data(
        n_rows=50, n_cols=30, rank=5, missing_ratio=0.3, random_state=42
    )
    print(f"Generated test data: {X.shape}, missing ratio: {1 - M.sum() / M.size:.2f}")

    # Test each baseline
    baselines = ["mean_imputation", "svd", "nmf"]

    for baseline_name in baselines:
        try:
            baseline = get_baseline_method(baseline_name)
            X_pred = baseline.fit_predict(X, M)

            from probmc.evaluation.metrics import compute_mae, compute_rmse

            rmse = compute_rmse(X, X_pred, M)
            mae = compute_mae(X, X_pred, M)

            print(f"{baseline_name}: RMSE={rmse:.4f}, MAE={mae:.4f}")

        except Exception as e:
            print(f"{baseline_name}: Error - {e}")

    # Test comparison function
    print("\nTesting baseline comparison...")
    results = run_baseline_comparison(X, M)

    for method, result in results.items():
        if result["success"]:
            print(f"{method}: RMSE={result['rmse']:.4f}, MAE={result['mae']:.4f}")
        else:
            print(f"{method}: Failed - {result['error']}")
