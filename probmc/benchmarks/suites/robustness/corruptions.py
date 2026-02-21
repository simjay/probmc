"""
Corruption utilities for robustness benchmarks.
"""

from typing import Tuple

import numpy as np


def inject_corruption(
    X: np.ndarray,
    M: np.ndarray,
    corruption_ratio: float,
    corruption_type: str,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject corruption into observed entries of the matrix.

    Args:
        X: Input matrix
        M: Binary mask (1 = observed, 0 = missing)
        corruption_ratio: Fraction of observed entries to corrupt
        corruption_type: Type of corruption ("outliers", "noise", "sparse_corruption")
        random_state: Random seed

    Returns:
        Tuple of (corrupted_X, corruption_mask) where corruption_mask indicates corrupted entries
    """
    rng = np.random.RandomState(random_state)
    observed_mask = M == 1
    n_observed = int(observed_mask.sum())

    if n_observed == 0:
        return X.copy(), np.zeros_like(M)

    n_corrupt = int(n_observed * corruption_ratio)

    if n_corrupt == 0:
        return X.copy(), np.zeros_like(M)

    observed_indices = np.where(observed_mask)
    corrupt_indices = rng.choice(
        len(observed_indices[0]), size=n_corrupt, replace=False
    )
    corrupt_rows = observed_indices[0][corrupt_indices]
    corrupt_cols = observed_indices[1][corrupt_indices]

    corruption_mask = np.zeros_like(M)
    corruption_mask[corrupt_rows, corrupt_cols] = 1

    non_corrupt_mask = observed_mask.copy()
    non_corrupt_mask[corrupt_rows, corrupt_cols] = False
    non_corrupt_values = X[non_corrupt_mask]
    
    if len(non_corrupt_values) > 0:
        mean_val = np.mean(non_corrupt_values)
        std_val = np.std(non_corrupt_values)
    else:
        observed_values = X[observed_mask]
        if len(observed_values) > 0:
            mean_val = np.mean(observed_values)
            std_val = np.std(observed_values)
        else:
            mean_val = 0.0
            std_val = 1.0

    X_corrupted = X.copy()

    if corruption_type == "outliers":
        X_corrupted = _apply_outlier_corruption(
            X_corrupted, corrupt_rows, corrupt_cols, mean_val, std_val, rng
        )
    elif corruption_type == "noise":
        X_corrupted = _apply_noise_corruption(
            X_corrupted, corrupt_rows, corrupt_cols, std_val, rng
        )
    elif corruption_type == "sparse_corruption":
        X_corrupted = _apply_sparse_corruption(
            X_corrupted, corrupt_rows, corrupt_cols, rng
        )
    else:
        raise ValueError(
            f"Unknown corruption type: {corruption_type}. "
            f"Must be 'outliers', 'noise', or 'sparse_corruption'"
        )

    return X_corrupted, corruption_mask


def _apply_outlier_corruption(
    X: np.ndarray,
    corrupt_rows: np.ndarray,
    corrupt_cols: np.ndarray,
    mean_val: float,
    std_val: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Apply outlier corruption - replace with extreme values."""
    outlier_values = rng.choice(
        [mean_val - 5 * std_val, mean_val + 5 * std_val],
        size=len(corrupt_rows),
    )
    X[corrupt_rows, corrupt_cols] = outlier_values

    return X


def _apply_noise_corruption(
    X: np.ndarray,
    corrupt_rows: np.ndarray,
    corrupt_cols: np.ndarray,
    noise_scale: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Apply noise corruption - add Gaussian noise."""
    noise = rng.normal(0, noise_scale, size=len(corrupt_rows))
    X[corrupt_rows, corrupt_cols] += noise

    return X


def _apply_sparse_corruption(
    X: np.ndarray,
    corrupt_rows: np.ndarray,
    corrupt_cols: np.ndarray,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Apply sparse corruption - set to zero (simulating sparse errors)."""
    X[corrupt_rows, corrupt_cols] = 0.0
    return X
