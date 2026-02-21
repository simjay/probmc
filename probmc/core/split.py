"""
Train/test splitting utilities for matrix completion.
"""

from typing import List, Tuple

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


def split_k_folds(
    M: np.ndarray, k: int = 5, random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Split observed entries into k folds for cross-validation.

    Each observed entry appears in exactly one validation fold.

    Args:
        M: Binary mask (1 = observed, 0 = missing)
        k: Number of folds
        random_state: Seed for reproducibility

    Returns:
        List of (train_mask, val_mask) tuples, one per fold.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")

    observed_indices = np.where(M == 1)
    n_observed = len(observed_indices[0])
    if n_observed == 0:
        raise ValueError("Mask M has no observed entries (all zeros)")
    if n_observed < k:
        raise ValueError(
            f"Need at least k={k} observed entries, got {n_observed}"
        )

    indices = np.arange(n_observed)
    rng = np.random.RandomState(random_state)
    rng.shuffle(indices)

    fold_assignments = np.array_split(indices, k)

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(k):
        val_indices = fold_assignments[fold_idx]
        val_rows = observed_indices[0][val_indices]
        val_cols = observed_indices[1][val_indices]

        val_mask = np.zeros_like(M)
        val_mask[val_rows, val_cols] = 1

        train_mask = M.copy()
        train_mask[val_rows, val_cols] = 0

        folds.append((train_mask, val_mask))

    return folds
