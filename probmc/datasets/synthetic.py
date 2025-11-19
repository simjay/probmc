"""
Synthetic dataset generation for matrix completion.
"""

from typing import Literal, Optional, Tuple

import numpy as np

from probmc.datasets.missingness import (
    create_mar_mask,
    create_mcar_mask,
    create_mnar_mask,
)


def generate_synthetic_data(
    n_rows: int = 100,
    n_cols: int = 50,
    rank: int = 5,
    noise_level: float = 0.1,
    missing_ratio: float = 0.3,
    pattern: Literal["mcar", "mar", "mnar"] = "mcar",
    random_state: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic matrix completion data.

    Args:
        n_rows: Number of rows
        n_cols: Number of columns
        rank: True rank of the underlying matrix
        noise_level: Standard deviation of Gaussian noise
        missing_ratio: Proportion of entries to mask
        pattern: Missingness pattern ('mcar', 'mar', 'mnar')
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X, M) where X is the matrix and M is the mask
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Generate low-rank matrix
    U_true = np.random.randn(n_rows, rank)
    V_true = np.random.randn(n_cols, rank)

    # Create true matrix
    X_true = U_true @ V_true.T

    # Add noise
    noise = np.random.randn(n_rows, n_cols) * noise_level
    X = X_true + noise

    # Create mask based on pattern
    if pattern == "mcar":
        M = create_mcar_mask((n_rows, n_cols), missing_ratio, random_state)
    elif pattern == "mar":
        M = create_mar_mask(X, missing_ratio, random_state=random_state)
    elif pattern == "mnar":
        M = create_mnar_mask(X, missing_ratio, random_state=random_state)
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    return X, M
