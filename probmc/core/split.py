"""
Train/test splitting utilities for matrix completion.
"""

from typing import Tuple

import numpy as np


def split_train_test(
    M: np.ndarray, test_ratio: float = 0.2, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split observed entries into train and test masks.

    Args:
        M: Binary mask (1 = observed, 0 = missing)
        test_ratio: Fraction of observed entries to use for testing
        random_state: Seed for reproducibility

    Returns:
        (train_mask, test_mask)
    """
    if not (0 < test_ratio < 1):
        raise ValueError(f"test_ratio must be between 0 and 1, got {test_ratio}")

    observed_indices = np.where(M == 1)
    n_observed = len(observed_indices[0])
    if n_observed == 0:
        raise ValueError("Mask M has no observed entries (all zeros)")

    n_test = int(n_observed * test_ratio)
    if n_test == 0:
        raise ValueError(
            f"test_ratio {test_ratio} results in 0 test entries. "
            f"Need at least {1.0 / n_observed:.2%} test_ratio."
        )

    indices = np.arange(n_observed)
    rng = np.random.RandomState(random_state)
    rng.shuffle(indices)

    test_indices = indices[:n_test]
    test_rows = observed_indices[0][test_indices]
    test_cols = observed_indices[1][test_indices]

    test_mask = np.zeros_like(M)
    test_mask[test_rows, test_cols] = 1

    train_mask = M.copy()
    train_mask[test_rows, test_cols] = 0

    return train_mask, test_mask
