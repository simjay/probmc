"""
Coat dataset loader for matrix completion.

The Coat dataset contains explicit ratings with selection bias (real MNAR).
Train set: self-selected items (biased)
Test set: random items (unbiased)
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def load_coat(
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load Coat dataset as matrix.

    The Coat dataset has:
    - train.ascii: Ratings for self-selected items (MNAR training set)
    - test.ascii: Ratings for random items (unbiased test set)

    Args:
        data_dir: Directory containing Coat data (if None, use data/coat)

    Returns:
        Tuple of (X_train, M_train, X_test, M_test)
        where X is the ratings matrix and M is the binary mask (1 = observed)
    """
    if data_dir is None:
        project_root = Path(__file__).parent.parent.parent.parent
        data_dir = str(project_root / "data" / "coat")

    data_dir_path = Path(data_dir)

    if not data_dir_path.exists():
        raise FileNotFoundError(
            f"Coat dataset not found at {data_dir_path}\n\n"
            "Please download the Coat dataset from:\n"
            "  https://www.cs.cornell.edu/~schnabts/mnar/\n\n"
            "And place it in the data/coat/ directory."
        )

    train_file = data_dir_path / "train.ascii"
    test_file = data_dir_path / "test.ascii"

    if not train_file.exists():
        raise FileNotFoundError(f"Train file not found: {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")

    X_train = np.loadtxt(train_file)
    X_test = np.loadtxt(test_file)

    M_train = (X_train != 0).astype(np.int8)
    M_test = (X_test != 0).astype(np.int8)

    X_train = X_train.astype(float)
    X_test = X_test.astype(float)
    X_train[M_train == 0] = np.nan
    X_test[M_test == 0] = np.nan

    print(
        f"Loaded Coat dataset: train {X_train.shape} (sparsity: {1 - M_train.sum()/M_train.size:.2%}), "
        f"test {X_test.shape} (sparsity: {1 - M_test.sum()/M_test.size:.2%})"
    )

    return X_train, M_train, X_test, M_test


def load_coat_combined(
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load Coat dataset with train and test combined into single matrix.

    This is useful when you want all available data in one matrix.
    Note: The test set is unbiased (random items), while train is biased (self-selected).

    Args:
        data_dir: Directory containing Coat data

    Returns:
        Tuple of (X, M) where X combines train and test, M is the combined mask
    """
    X_train, M_train, X_test, M_test = load_coat(data_dir)

    X_combined = X_train.copy()
    M_combined = M_train.copy()

    test_mask = M_test == 1
    X_combined[test_mask] = X_test[test_mask]
    M_combined[test_mask] = M_test[test_mask]

    print(f"Combined Coat dataset: {X_combined.shape}")

    return X_combined, M_combined
