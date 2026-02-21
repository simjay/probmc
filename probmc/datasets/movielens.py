"""
MovieLens dataset loader for matrix completion.
"""

from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd


def locate_movielens(
    size: Literal["100k", "1m", "10m", "20m"] = "100k", data_dir: Optional[str] = None
) -> str:
    """
    Locate MovieLens dataset in data directory.

    Does NOT download - datasets must be pre-downloaded with 'make download-data'.

    Args:
        size: Dataset size ('100k', '1m', '10m')
        data_dir: Directory containing data (if None, use data/movielens)

    Returns:
        Path to data directory

    Raises:
        FileNotFoundError: If dataset not found
    """
    if data_dir is None:
        # Get project root and use data/ directory
        project_root = Path(__file__).parent.parent.parent
        data_dir = str(project_root / "data" / "movielens")

    data_dir_path = Path(data_dir)

    if size not in ["100k", "1m", "10m", "20m"]:
        raise ValueError(f"Unknown size: {size}. Available: ['100k', '1m', '10m', '20m']")

    # Map size parameter to actual directory names
    size_to_dir = {
        "100k": "ml-latest-small",  # MovieLens 100K is actually named ml-latest-small
        "1m": "ml-1m",
        "10m": "ml-10M100K",  # MovieLens 10M is actually named ml-10M100K
        "20m": "ml-20m",  # MovieLens 20M
    }
    extract_dir = data_dir_path / size_to_dir[size]

    # Check if dataset exists
    if not extract_dir.exists():
        raise FileNotFoundError(
            f"MovieLens {size} dataset not found at {extract_dir}\n\n"
            "Please download datasets first:\n"
            "  make download-data\n\n"
            "Or download manually from:\n"
            "  https://grouplens.org/datasets/movielens/"
        )

    return str(extract_dir)


def load_movielens(
    size: Literal["100k", "1m", "10m", "20m"] = "100k",
    min_ratings: int = 10,
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load MovieLens dataset as matrix.

    Args:
        size: Dataset size ('100k', '1m', '10m')
        min_ratings: Minimum number of ratings per user/movie
        data_dir: Directory containing data

    Returns:
        Tuple of (X, M) where X is the ratings matrix and M is the mask
    """
    # Download data if needed
    data_path = locate_movielens(size, data_dir)

    # Load ratings
    # data_path is already the extracted directory (e.g., data/movielens/ml-1m)
    if size == "100k":
        ratings_file = Path(data_path) / "ratings.csv"
    elif size in ["1m", "10m"]:
        ratings_file = Path(data_path) / "ratings.dat"
    else:  # 20m
        ratings_file = Path(data_path) / "ratings.csv"

    if not ratings_file.exists():
        raise FileNotFoundError(f"Ratings file not found: {ratings_file}")

    # Read ratings
    if size == "100k" or size == "20m":
        # 100k and 20m use CSV format
        df = pd.read_csv(ratings_file)
        user_col, item_col, rating_col = "userId", "movieId", "rating"
    else:
        # 1m and 10m use :: separator format
        df = pd.read_csv(
            ratings_file,
            sep="::",
            header=None,
            names=["userId", "movieId", "rating", "timestamp"],
            engine="python",
        )
        user_col, item_col, rating_col = "userId", "movieId", "rating"

    # Filter by minimum ratings
    user_counts = df[user_col].value_counts()
    movie_counts = df[item_col].value_counts()

    valid_users = user_counts[user_counts >= min_ratings].index.tolist()
    valid_movies = movie_counts[movie_counts >= min_ratings].index.tolist()

    df_filtered = df[
        (df[user_col].isin(valid_users)) & (df[item_col].isin(valid_movies))
    ]

    # Create user and movie mappings
    user_to_idx = {user: idx for idx, user in enumerate(valid_users)}
    movie_to_idx = {movie: idx for idx, movie in enumerate(valid_movies)}

    # Create matrix
    n_users = len(valid_users)
    n_movies = len(valid_movies)

    X = np.full((n_users, n_movies), np.nan)
    M = np.zeros((n_users, n_movies), dtype=np.int8)

    for _, row in df_filtered.iterrows():
        user_idx = user_to_idx[row[user_col]]
        movie_idx = movie_to_idx[row[item_col]]
        X[user_idx, movie_idx] = row[rating_col]
        M[user_idx, movie_idx] = 1

    print(f"Loaded MovieLens {size}: {X.shape}, " f"sparsity: {1 - M.sum()/M.size:.2%}")

    return X, M
