"""
Utility functions for matrix completion operations.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD  # type: ignore


def normalize_matrix(
    X: np.ndarray,
    M: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Normalize matrix using standard (zero-mean, unit-variance) normalization.

    When *M* is provided, mean and std are computed only from observed
    entries ``X[M == 1]``, preventing test-data leakage in MNAR setups
    where *X* may contain values at both train and test positions.

    Args:
        X: Input matrix
        M: Optional binary mask (1 = observed). If provided, statistics
           are computed from observed entries only.

    Returns:
        Normalized matrix and normalization parameters
    """
    if M is not None:
        values = X[M == 1]
    else:
        finite = np.isfinite(X)
        values = X[finite] if not np.all(finite) else X.ravel()

    mean = float(np.mean(values))
    std = float(np.std(values))

    X_norm = (X - mean) / (std + 1e-8)
    params = {"mean": mean, "std": std}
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
    return X_norm * params["std"] + params["mean"]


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

    if not np.all((M == 0) | (M == 1)):
        raise ValueError("Mask must be binary (0 or 1)")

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


def initialize_latent_factors(
    X: np.ndarray,
    M: np.ndarray,
    rank: int,
    random_state: Optional[int] = None,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Initialize latent factors U and V using SVD on observed entries.

    When *sample_weights* are provided the observed values are multiplied
    by self-normalized weights before SVD so that the low-rank
    approximation targets the reweighted (e.g. IPS-debiased) population
    rather than the biased observation distribution.

    Args:
        X: Input matrix
        M: Binary mask
        rank: Rank for factorization
        random_state: Random seed
        sample_weights: Optional per-entry weights, same shape as X.
            Used for IPS-weighted SVD initialisation.

    Returns:
        Tuple of (U, V) latent factors
    """
    validate_inputs(X, M)

    n_rows, n_cols = X.shape

    if random_state is not None:
        np.random.seed(random_state)

    try:
        row_idx, col_idx = np.where(M == 1)
        if len(row_idx) > 0:
            X_obs = X[row_idx, col_idx]

            if sample_weights is not None:
                w = sample_weights[row_idx, col_idx]
                w = w / w.sum() * len(w)  # self-normalise to stabilise SVD
                X_obs = X_obs * w

            sparse_X = csr_matrix(
                (X_obs, (row_idx, col_idx)), shape=(n_rows, n_cols)
            )

            svd = TruncatedSVD(n_components=rank, random_state=random_state)
            svd.fit(sparse_X)

            U = svd.transform(sparse_X)
            V = svd.components_.T

    except Exception:
        U = np.random.randn(n_rows, rank) * 0.1
        V = np.random.randn(n_cols, rank) * 0.1

    return U, V


