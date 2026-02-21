"""
Yahoo! R3 dataset loader for matrix completion.

The Yahoo! R3 dataset contains ratings with randomized exposure test set,
providing gold-standard unbiased evaluation for MNAR scenarios.
"""

from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd


def load_yahoo_r3(
    split: Literal["train", "test", "combined"] = "combined",
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load Yahoo! R3 dataset as matrix.

    The Yahoo! R3 dataset has:
    - user.txt: Training set (self-selected items, MNAR)
    - random.txt: Test set (randomized exposure, unbiased)
    - sampling_data.txt: Additional sampling data (optional)

    Args:
        split: Which split to load ('train', 'test', or 'combined')
        data_dir: Directory containing Yahoo R3 data (if None, use data/yahoo_r3)

    Returns:
        Tuple of (X, M) where X is the ratings matrix and M is the binary mask (1 = observed)
    """
    if data_dir is None:
        project_root = Path(__file__).parent.parent.parent.parent
        data_dir = str(project_root / "data" / "yahoo_r3")

    data_dir_path = Path(data_dir)

    if not data_dir_path.exists():
        raise FileNotFoundError(
            f"Yahoo R3 dataset not found at {data_dir_path}\n\n"
            "Please download the Yahoo R3 dataset from:\n"
            "  https://www.kaggle.com/datasets/limitiao/yahoor3\n\n"
            "And place it in the data/yahoo_r3/ directory."
        )

    train_file = data_dir_path / "user.txt"
    test_file = data_dir_path / "random.txt"

    if not train_file.exists():
        raise FileNotFoundError(f"Train file not found: {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")

    # Load training data (user.txt: user,item,rating format)
    df_train = pd.read_csv(
        train_file,
        header=None,
        names=["user", "item", "rating"],
    )

    # Load test data (random.txt: user,item,rating format)
    df_test = pd.read_csv(
        test_file,
        header=None,
        names=["user", "item", "rating"],
    )

    # Get unique users and items across both splits
    all_users = sorted(set(df_train["user"].unique()) | set(df_test["user"].unique()))
    all_items = sorted(set(df_train["item"].unique()) | set(df_test["item"].unique()))

    # Create mappings
    user_to_idx = {user: idx for idx, user in enumerate(all_users)}
    item_to_idx = {item: idx for idx, item in enumerate(all_items)}

    n_users = len(all_users)
    n_items = len(all_items)

    if split == "train":
        # Return only training data
        X = np.full((n_users, n_items), np.nan)
        M = np.zeros((n_users, n_items), dtype=np.int8)

        for _, row in df_train.iterrows():
            user_idx = user_to_idx[row["user"]]
            item_idx = item_to_idx[row["item"]]
            X[user_idx, item_idx] = row["rating"]
            M[user_idx, item_idx] = 1

        print(
            f"Loaded Yahoo R3 train: {X.shape}, "
            f"sparsity: {1 - M.sum()/M.size:.2%}"
        )

    elif split == "test":
        # Return only test data
        X = np.full((n_users, n_items), np.nan)
        M = np.zeros((n_users, n_items), dtype=np.int8)

        for _, row in df_test.iterrows():
            user_idx = user_to_idx[row["user"]]
            item_idx = item_to_idx[row["item"]]
            X[user_idx, item_idx] = row["rating"]
            M[user_idx, item_idx] = 1

        print(
            f"Loaded Yahoo R3 test: {X.shape}, "
            f"sparsity: {1 - M.sum()/M.size:.2%}"
        )

    else:  # combined
        # Combine train and test (test entries override train if they overlap)
        X = np.full((n_users, n_items), np.nan)
        M = np.zeros((n_users, n_items), dtype=np.int8)

        # Add training data
        for _, row in df_train.iterrows():
            user_idx = user_to_idx[row["user"]]
            item_idx = item_to_idx[row["item"]]
            X[user_idx, item_idx] = row["rating"]
            M[user_idx, item_idx] = 1

        # Add test data (overwrites train if overlap)
        for _, row in df_test.iterrows():
            user_idx = user_to_idx[row["user"]]
            item_idx = item_to_idx[row["item"]]
            X[user_idx, item_idx] = row["rating"]
            M[user_idx, item_idx] = 1

        print(
            f"Loaded Yahoo R3 combined: {X.shape}, "
            f"sparsity: {1 - M.sum()/M.size:.2%}"
        )

    return X, M


def load_yahoo_r3_train_test(
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load Yahoo R3 dataset with separate train and test sets.

    Args:
        data_dir: Directory containing Yahoo R3 data

    Returns:
        Tuple of (X_train, M_train, X_test, M_test)
    """
    X_train, M_train = load_yahoo_r3("train", data_dir)
    X_test, M_test = load_yahoo_r3("test", data_dir)
    return X_train, M_train, X_test, M_test
