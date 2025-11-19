"""
Missingness masking utilities for matrix completion.
"""

from typing import Optional, Tuple

import numpy as np


def create_mcar_mask(
    shape: Tuple[int, int], missing_ratio: float, random_state: Optional[int] = None
) -> np.ndarray:
    """
    Create Missing Completely At Random (MCAR) mask.

    Args:
        shape: Shape of the matrix (n_rows, n_cols)
        missing_ratio: Target proportion of missing entries
        random_state: Random seed for reproducibility

    Returns:
        Binary mask where 1 indicates observed, 0 indicates missing
    """
    if random_state is not None:
        np.random.seed(random_state)

    mask = np.random.random(shape) > missing_ratio
    return mask.astype(np.int8)


def create_mar_mask(
    X: np.ndarray,
    missing_ratio: float,
    bias_factor: float = 2.0,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Create Missing At Random (MAR) mask based on observed values.

    Args:
        X: Input matrix
        missing_ratio: Target proportion of missing entries
        bias_factor: Factor controlling bias towards higher values
        random_state: Random seed for reproducibility

    Returns:
        Binary mask where 1 indicates observed, 0 indicates missing
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Normalize X to [0, 1] for bias calculation
    X_norm = (X - X.min()) / (X.max() - X.min() + 1e-8)

    # Create bias towards higher values
    bias = np.exp(bias_factor * X_norm)
    bias = bias / bias.max()

    # Adjust missing probability based on bias
    missing_prob = missing_ratio * bias

    mask = np.random.random(X.shape) > missing_prob
    return mask.astype(np.int8)


def create_mnar_mask(
    X: np.ndarray,
    missing_ratio: float,
    threshold: Optional[float] = None,
    random_state: Optional[int] = None,
) -> np.ndarray:
    """
    Create Missing Not At Random (MNAR) mask based on missing values themselves.

    Args:
        X: Input matrix
        missing_ratio: Target proportion of missing entries
        threshold: Value threshold for missingness (if None, use quantile)
        random_state: Random seed for reproducibility

    Returns:
        Binary mask where 1 indicates observed, 0 indicates missing
    """
    if random_state is not None:
        np.random.seed(random_state)

    if threshold is None:
        # Use quantile to determine threshold
        threshold = float(np.quantile(X, missing_ratio))

    # Create mask where lower values are more likely to be missing
    mask = X >= threshold

    # Add some randomness to avoid deterministic pattern
    noise = np.random.random(X.shape) < 0.1
    mask = mask | noise

    return mask.astype(np.int8)


def apply_mask(X: np.ndarray, M: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
    """
    Apply mask to matrix, replacing masked values with fill_value.

    Args:
        X: Input matrix
        M: Binary mask (1 for observed, 0 for missing)
        fill_value: Value to use for missing entries

    Returns:
        Masked matrix
    """
    X_masked = X.copy()
    X_masked[M == 0] = fill_value
    return X_masked


def get_observed_indices(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get row and column indices of observed entries.

    Args:
        M: Binary mask

    Returns:
        Tuple of (row_indices, col_indices) for observed entries
    """
    result = np.where(M == 1)
    return result[0], result[1]


def compute_missing_ratio(M: np.ndarray) -> float:
    """
    Compute the ratio of missing entries in the mask.

    Args:
        M: Binary mask

    Returns:
        Ratio of missing entries (0-1)
    """
    return float(1.0 - M.sum() / M.size)


def validate_mask(M: np.ndarray) -> None:
    """
    Validate mask matrix.

    Args:
        M: Binary mask

    Raises:
        ValueError: If mask is invalid
    """
    if M.size == 0:
        raise ValueError("Mask cannot be empty")

    if not np.all(np.isin(M, [0, 1])):
        raise ValueError("Mask must contain only 0s and 1s")

    if M.ndim != 2:
        raise ValueError("Mask must be 2-dimensional")
