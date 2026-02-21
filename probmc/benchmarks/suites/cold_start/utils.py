"""
Utilities for cold-start benchmarks.

Includes split functions for k-shot and cold user/item evaluation.
"""

from typing import Tuple

import numpy as np


def create_k_shot_split(
    X: np.ndarray,
    M: np.ndarray,
    k: int = 5,
    split_by: str = "user",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create k-shot split for cold-start evaluation.

    For each user/item, keep only k observations in training set,
    rest go to test set. Tests few-shot learning capability.

    Args:
        X: Data matrix
        M: Binary mask (1 = observed, 0 = missing)
        k: Number of shots (observations per user/item to keep in training)
        split_by: "user" or "item" - which dimension to split by
        random_state: Random seed

    Returns:
        Tuple of (X, train_mask, test_mask)
    """
    rng = np.random.RandomState(random_state)
    train_mask = np.zeros_like(M)
    test_mask = np.zeros_like(M)

    if split_by == "user":
        n_rows = M.shape[0]
        for i in range(n_rows):
            user_observed = np.where(M[i, :] == 1)[0]
            if len(user_observed) > k:
                rng.shuffle(user_observed)
                train_items = user_observed[:k]
                test_items = user_observed[k:]

                train_mask[i, train_items] = 1
                test_mask[i, test_items] = 1
            elif len(user_observed) > 0:
                train_mask[i, user_observed] = 1
    elif split_by == "item":
        n_cols = M.shape[1]
        for j in range(n_cols):
            item_observed = np.where(M[:, j] == 1)[0]
            if len(item_observed) > k:
                rng.shuffle(item_observed)
                train_users = item_observed[:k]
                test_users = item_observed[k:]

                train_mask[train_users, j] = 1
                test_mask[test_users, j] = 1
            elif len(item_observed) > 0:
                train_mask[item_observed, j] = 1
    else:
        raise ValueError(f"split_by must be 'user' or 'item', got {split_by}")

    return X, train_mask, test_mask


def create_cold_user_split(
    X: np.ndarray,
    M: np.ndarray,
    cold_ratio: float = 0.2,
    min_train_obs: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create cold-user split: some users have no training data.

    Randomly select a fraction of users to be "cold" (no training data),
    ensuring remaining users have sufficient training observations.

    Args:
        X: Data matrix
        M: Binary mask (1 = observed, 0 = missing)
        cold_ratio: Fraction of users to make cold (no training data)
        min_train_obs: Minimum number of observations required for a user to be in training set
        random_state: Random seed

    Returns:
        Tuple of (X, train_mask, test_mask)
    """
    rng = np.random.RandomState(random_state)
    n_rows = M.shape[0]

    user_obs_counts = M.sum(axis=1)
    warm_users = np.where(user_obs_counts >= min_train_obs)[0]

    if len(warm_users) == 0:
        raise ValueError(f"No users have at least {min_train_obs} observations")

    n_cold = int(len(warm_users) * cold_ratio)
    if n_cold == 0:
        n_cold = 1

    rng.shuffle(warm_users)
    cold_users = warm_users[:n_cold]
    train_users = warm_users[n_cold:]

    train_mask = np.zeros_like(M)
    test_mask = np.zeros_like(M)

    train_mask[train_users, :] = M[train_users, :]
    test_mask[cold_users, :] = M[cold_users, :]

    return X, train_mask, test_mask


def create_cold_item_split(
    X: np.ndarray,
    M: np.ndarray,
    cold_ratio: float = 0.2,
    min_train_obs: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create cold-item split: some items have no training data.

    Randomly select a fraction of items to be "cold" (no training data),
    ensuring remaining items have sufficient training observations.

    Args:
        X: Data matrix
        M: Binary mask (1 = observed, 0 = missing)
        cold_ratio: Fraction of items to make cold (no training data)
        min_train_obs: Minimum number of observations required for an item to be in training set
        random_state: Random seed

    Returns:
        Tuple of (X, train_mask, test_mask)
    """
    rng = np.random.RandomState(random_state)
    n_cols = M.shape[1]

    item_obs_counts = M.sum(axis=0)
    warm_items = np.where(item_obs_counts >= min_train_obs)[0]

    if len(warm_items) == 0:
        raise ValueError(f"No items have at least {min_train_obs} observations")

    n_cold = int(len(warm_items) * cold_ratio)
    if n_cold == 0:
        n_cold = 1

    rng.shuffle(warm_items)
    cold_items = warm_items[:n_cold]
    train_items = warm_items[n_cold:]

    train_mask = np.zeros_like(M)
    test_mask = np.zeros_like(M)

    train_mask[:, train_items] = M[:, train_items]
    test_mask[:, cold_items] = M[:, cold_items]

    return X, train_mask, test_mask
