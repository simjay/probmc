"""
Synthetic dataset generation with configurable missingness patterns.

Uses pyampute library to introduce MCAR, MAR, and MNAR missingness patterns.
"""

from typing import Tuple

import numpy as np
import pandas as pd


def generate_synthetic_matrix(
    n_rows: int = 500,
    n_cols: int = 200,
    rank: int = 10,
    noise_level: float = 0.1,
    random_state: int = 42,
) -> np.ndarray:
    """
    Generate complete matrix with specified rank.

    Args:
        n_rows: Number of rows
        n_cols: Number of columns
        rank: Rank of the matrix.
              - rank < min(n_rows, n_cols): Low-rank matrix (standard case)
              - rank = min(n_rows, n_cols): Full-rank matrix
              - rank > min(n_rows, n_cols): Over-complete (will be clamped to min(n_rows, n_cols))
        noise_level: Standard deviation of Gaussian noise
        random_state: Random seed

    Returns:
        Complete matrix X of shape (n_rows, n_cols) with specified rank
    """
    rng = np.random.RandomState(random_state)

    # Clamp rank to valid range: 1 <= rank <= min(n_rows, n_cols)
    max_rank = min(n_rows, n_cols)
    rank = max(1, min(rank, max_rank))

    # Generate U (n_rows x rank) and V (n_cols x rank)
    U = rng.randn(n_rows, rank)
    V = rng.randn(n_cols, rank)

    # Generate low-rank matrix: X = U @ V.T
    X = U @ V.T

    # Add Gaussian noise
    if noise_level > 0:
        noise = rng.randn(n_rows, n_cols) * noise_level
        X = X + noise

    return X


def apply_missingness_pattern(
    X: np.ndarray,
    pattern: str,  # "mcar", "mar", "mnar"
    missing_ratio: float = 0.3,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply missingness pattern using pyampute.

    Args:
        X: Complete matrix (n_rows, n_cols)
        pattern: Missingness pattern ("mcar", "mar", "mnar")
        missing_ratio: Target proportion of missing values
        random_state: Random seed

    Returns:
        Tuple of (X_masked, M) where:
        - X_masked: Matrix with missing values (NaN)
        - M: Binary mask (1 = observed, 0 = missing)
    """
    n_rows, n_cols = X.shape
    rng = np.random.RandomState(random_state)

    if pattern.lower() == "mcar":
        # MCAR: Missing Completely At Random - simple random sampling
        # For MCAR, we can use simple random sampling which is more straightforward
        total_entries = n_rows * n_cols
        n_missing = int(total_entries * missing_ratio)

        # Create flat mask and randomly set missing entries
        flat_mask = np.ones(total_entries, dtype=int)
        missing_indices = rng.choice(total_entries, size=n_missing, replace=False)
        flat_mask[missing_indices] = 0

        # Reshape to matrix shape
        M = flat_mask.reshape(n_rows, n_cols)

        # Apply mask to X
        X_masked = X.copy()
        X_masked[M == 0] = 0  # Set missing to 0 for consistency

        return X_masked, M

    if pattern.lower() not in {"mar", "mnar"}:
        raise ValueError(
            f"Unknown pattern: {pattern}. Must be 'mcar', 'mar', or 'mnar'"
        )
    from pyampute.ampute import MultivariateAmputation

    # For MAR and MNAR, use pyampute which handles dependencies
    # Convert matrix to DataFrame (pyampute works with DataFrames)
    df = pd.DataFrame(X, columns=[f"col_{i}" for i in range(n_cols)])

    if pattern.lower() == "mar":
        # MAR: Missing At Random - missingness depends on observed values
        # Leave first column fully observed, apply missingness to others based on first column
        incomplete_vars = list(range(1, n_cols))  # All columns except first
        weights = [1.0] + [0.0] * (n_cols - 1)  # First column influences missingness
        amputer = MultivariateAmputation(
            prop=missing_ratio,
            patterns=[
                {
                    "incomplete_vars": incomplete_vars,
                    "mechanism": "MAR",
                    "weights": weights,
                }
            ],
            seed=random_state,
        )
    else:
        # MNAR: Missing Not At Random - missingness depends on missing values themselves
        # Apply missingness to all columns, with each column's value influencing its own missingness
        incomplete_vars = list(range(n_cols))
        # Create weights where each column influences its own missingness
        weights = np.eye(
            n_cols
        ).tolist()  # Identity matrix - each column influences itself
        amputer = MultivariateAmputation(
            prop=missing_ratio,
            patterns=[
                {
                    "incomplete_vars": incomplete_vars,
                    "mechanism": "MNAR",
                    "weights": weights[0],
                }
            ],
            seed=random_state,
        )

    # Apply missingness
    df_missing = amputer.fit_transform(df)

    # Convert back to numpy array
    X_masked = df_missing.values

    # Create binary mask (1 = observed, 0 = missing)
    M = (~pd.isna(df_missing)).astype(int).values

    # Replace NaN with 0 in X_masked for consistency with existing code
    X_masked = np.where(pd.isna(df_missing), 0, X_masked)

    return X_masked, M


def generate_synthetic_data(
    n_rows: int = 500,
    n_cols: int = 200,
    rank: int = 10,
    noise_level: float = 0.1,
    pattern: str = "mcar",  # "mcar", "mar", "mnar"
    missing_ratio: float = 0.3,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic dataset with missingness pattern.

    Args:
        n_rows: Number of rows
        n_cols: Number of columns
        rank: Rank of the underlying matrix.
              - Low values (e.g., 10): Standard low-rank case
              - High values (e.g., min(n_rows, n_cols)): Full-rank case
        noise_level: Standard deviation of Gaussian noise
        pattern: Missingness pattern
        missing_ratio: Target proportion of missing values
        random_state: Random seed

    Returns:
        Tuple of (X, M) where X has missing values and M is the mask
    """
    # 1. Generate complete matrix with specified rank
    X_complete = generate_synthetic_matrix(
        n_rows=n_rows,
        n_cols=n_cols,
        rank=rank,
        noise_level=noise_level,
        random_state=random_state,
    )

    # 2. Apply missingness pattern using pyampute
    X, M = apply_missingness_pattern(
        X_complete,
        pattern=pattern,
        missing_ratio=missing_ratio,
        random_state=random_state,
    )

    # 3. Return (X, M)
    return X, M
