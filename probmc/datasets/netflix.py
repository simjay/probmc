"""
Netflix Prize dataset loader for matrix completion.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


def download_netflix(data_dir: Optional[str] = None) -> str:
    """
    Locate Netflix Prize dataset in data directory.

    Does NOT download - dataset must be pre-downloaded with 'make download-data'.

    Args:
        data_dir: Directory containing data (if None, use data/netflix)

    Returns:
        Path to data directory

    Raises:
        FileNotFoundError: If dataset not found
    """
    if data_dir is None:
        # Get project root and use data/ directory
        project_root = Path(__file__).parent.parent.parent
        data_dir = str(project_root / "data" / "netflix")

    data_dir_path = Path(data_dir)

    # Check if dataset exists
    if not data_dir_path.exists() or not any(data_dir_path.glob("*.txt")):
        raise FileNotFoundError(
            f"Netflix Prize dataset not found at {data_dir_path}\n\n"
            "Please download datasets first:\n"
            "  make download-data\n\n"
            "Note: Netflix Prize requires Kaggle authentication.\n"
            "See: https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data"
        )

    return str(data_dir_path)


def load_netflix(
    min_ratings: int = 10,
    max_users: Optional[int] = None,
    max_movies: Optional[int] = None,
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load Netflix Prize dataset as matrix.

    The Netflix Prize dataset contains ~100M ratings from ~480K users on ~18K movies.
    This loader filters users/movies by minimum ratings and optionally limits the size.

    Args:
        min_ratings: Minimum number of ratings per user/movie
        max_users: Maximum number of users to include (None = all)
        max_movies: Maximum number of movies to include (None = all)
        data_dir: Directory containing data

    Returns:
        Tuple of (X, M) where X is the ratings matrix and M is the mask

    Raises:
        FileNotFoundError: If dataset files not found
    """
    # Get data directory
    data_path = download_netflix(data_dir)
    data_path = Path(data_path)

    # Load all rating files
    all_ratings = []

    for i in range(1, 5):
        file_path = data_path / f"combined_data_{i}.txt"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Netflix data file not found: {file_path}\n"
                "Please run: make download-data"
            )

        # Parse Netflix format (movie_id: followed by user_id,rating,date lines)
        current_movie = None
        ratings_data = []

        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.endswith(":"):
                    # Movie ID line
                    current_movie = int(line[:-1])
                else:
                    # Rating line: user_id,rating,date
                    parts = line.split(",")
                    user_id = int(parts[0])
                    rating = float(parts[1])
                    ratings_data.append(
                        {"userId": user_id, "movieId": current_movie, "rating": rating}
                    )

        all_ratings.extend(ratings_data)

    # Convert to DataFrame
    df = pd.DataFrame(all_ratings)

    # Filter by minimum ratings
    user_counts = df["userId"].value_counts()
    movie_counts = df["movieId"].value_counts()

    valid_users = user_counts[user_counts >= min_ratings].index.tolist()
    valid_movies = movie_counts[movie_counts >= min_ratings].index.tolist()

    # Optionally limit to top users/movies (by rating count)
    if max_users is not None and len(valid_users) > max_users:
        valid_users = user_counts.nlargest(max_users).index.tolist()

    if max_movies is not None and len(valid_movies) > max_movies:
        valid_movies = movie_counts.nlargest(max_movies).index.tolist()

    df_filtered = df[
        (df["userId"].isin(valid_users)) & (df["movieId"].isin(valid_movies))
    ]

    # Create user and movie mappings
    user_to_idx = {user: idx for idx, user in enumerate(sorted(valid_users))}
    movie_to_idx = {movie: idx for idx, movie in enumerate(sorted(valid_movies))}

    # Create matrix
    n_users = len(valid_users)
    n_movies = len(valid_movies)

    X = np.full((n_users, n_movies), np.nan)
    M = np.zeros((n_users, n_movies), dtype=np.int8)

    for _, row in df_filtered.iterrows():
        user_idx = user_to_idx[row["userId"]]
        movie_idx = movie_to_idx[row["movieId"]]
        X[user_idx, movie_idx] = row["rating"]
        M[user_idx, movie_idx] = 1

    sparsity = 1 - M.sum() / M.size
    print(f"Loaded Netflix Prize: {X.shape}, sparsity: {sparsity:.2%}")

    return X, M


def load_netflix_sample(
    n_users: int = 1000,
    n_movies: int = 500,
    min_ratings: int = 10,
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a sample of the Netflix Prize dataset.

    Convenience function for loading a manageable subset.
    Useful for quick experiments and development.

    Args:
        n_users: Number of users to include
        n_movies: Number of movies to include
        min_ratings: Minimum number of ratings per user/movie
        data_dir: Directory containing data

    Returns:
        Tuple of (X, M) where X is the ratings matrix and M is the mask
    """
    return load_netflix(
        min_ratings=min_ratings,
        max_users=n_users,
        max_movies=n_movies,
        data_dir=data_dir,
    )
