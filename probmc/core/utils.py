"""
Utility functions for matrix completion operations.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD  # type: ignore

from probmc.datasets.missingness import get_observed_indices, validate_mask


def normalize_matrix(
    X: np.ndarray, method: str = "standard"
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Normalize matrix using specified method.

    Args:
        X: Input matrix
        method: Normalization method ('standard', 'minmax', 'robust')

    Returns:
        Normalized matrix and normalization parameters
    """
    if method == "standard":
        mean = np.nanmean(X)
        std = np.nanstd(X)
        X_norm = (X - mean) / (std + 1e-8)
        params = {"mean": mean, "std": std, "method": method}

    elif method == "minmax":
        min_val = np.nanmin(X)
        max_val = np.nanmax(X)
        X_norm = (X - min_val) / (max_val - min_val + 1e-8)
        params = {"min": min_val, "max": max_val, "method": method}

    elif method == "robust":
        median = np.nanmedian(X)
        mad = np.nanmedian(np.abs(X - median))
        X_norm = (X - median) / (mad + 1e-8)
        params = {"median": median, "mad": mad, "method": method}

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return X_norm, params


def denormalize_matrix(X_norm: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """
    Denormalize matrix using stored parameters.

    Args:
        X_norm: Normalized matrix
        params: Normalization parameters from normalize_matrix

    Returns:
        Denormalized matrix
    """
    method = params["method"]

    if method == "standard":
        return X_norm * params["std"] + params["mean"]
    elif method == "minmax":
        return X_norm * (params["max"] - params["min"]) + params["min"]
    elif method == "robust":
        return X_norm * params["mad"] + params["median"]
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def validate_inputs(X: np.ndarray, M: np.ndarray) -> None:
    """
    Validate input matrix and mask.

    Args:
        X: Input matrix
        M: Binary mask

    Raises:
        ValueError: If inputs are invalid
    """
    validate_matrix(X)
    validate_mask(M)

    if X.shape != M.shape:
        raise ValueError(f"Shape mismatch: X {X.shape} vs M {M.shape}")


def validate_matrix(X: np.ndarray) -> None:
    """
    Validate matrix.

    Args:
        X: Input matrix

    Raises:
        ValueError: If matrix is invalid
    """
    if X.size == 0:
        raise ValueError("Matrix cannot be empty")

    if X.ndim != 2:
        raise ValueError("Matrix must be 2-dimensional")


def check_compatibility(X: np.ndarray, M: np.ndarray) -> None:
    """
    Check compatibility between matrix and mask.

    Args:
        X: Input matrix
        M: Binary mask

    Raises:
        ValueError: If matrix and mask are incompatible
    """
    if X.shape != M.shape:
        raise ValueError(f"Shape mismatch: X {X.shape} vs M {M.shape}")

    if X.size == 0 or M.size == 0:
        raise ValueError("Matrix and mask cannot be empty")


def initialize_latent_factors(
    X: np.ndarray, M: np.ndarray, rank: int, random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Initialize latent factors U and V using SVD on observed entries.

    Args:
        X: Input matrix
        M: Binary mask
        rank: Rank for factorization
        random_state: Random seed

    Returns:
        Tuple of (U, V) latent factors
    """
    validate_inputs(X, M)

    n_rows, n_cols = X.shape

    # Initialize U and V randomly
    if random_state is not None:
        np.random.seed(random_state)

    # Use SVD on observed entries for initialization
    # Alternative initializations (e.g., leveraging mask structure)
    # may be explored separately
    try:
        # Create sparse matrix from observed entries
        row_idx, col_idx = get_observed_indices(M)
        if len(row_idx) > 0:
            X_obs = X[row_idx, col_idx]

            # Create sparse matrix
            sparse_X = csr_matrix(
                (X_obs, (row_idx, col_idx)), shape=(X.shape[0], X.shape[1])
            )

            # Apply SVD
            svd = TruncatedSVD(n_components=rank, random_state=random_state)
            svd.fit(sparse_X)

            U = svd.transform(sparse_X)
            V = svd.components_.T

    except Exception:
        # Fallback to random initialization if SVD fails
        U = np.random.randn(n_rows, rank) * 0.1
        V = np.random.randn(n_cols, rank) * 0.1

    return U, V
