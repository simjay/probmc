"""
Dataset loading utilities for core models.
"""

from typing import Any, Dict, Tuple

import numpy as np

from probmc.datasets.movielens import load_movielens
from probmc.datasets.synthetic import generate_synthetic_data


def load_dataset(dataset_config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load dataset based on configuration.

    Args:
        dataset_config: Dataset configuration dictionary

    Returns:
        Tuple of (X, M) where X is the matrix and M is the mask
    """
    dataset_type = dataset_config.get("type", "synthetic")

    if dataset_type == "synthetic":
        return load_synthetic_dataset(dataset_config)
    elif dataset_type == "movielens":
        return load_movielens_dataset(dataset_config)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def load_synthetic_dataset(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load synthetic dataset based on configuration.

    Args:
        config: Synthetic dataset configuration

    Returns:
        Tuple of (X, M) where X is the matrix and M is the mask
    """
    # Extract parameters with defaults
    n_rows = config.get("n_rows", 100)
    n_cols = config.get("n_cols", 50)
    rank = config.get("rank", 5)
    noise_level = config.get("noise_level", 0.1)
    missing_ratio = config.get("missing_ratio", 0.3)
    pattern = config.get("pattern", "mcar")
    random_state = config.get("random_state", 42)

    return generate_synthetic_data(
        n_rows=n_rows,
        n_cols=n_cols,
        rank=rank,
        noise_level=noise_level,
        missing_ratio=missing_ratio,
        pattern=pattern,
        random_state=random_state,
    )


def load_movielens_dataset(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load MovieLens dataset based on configuration.

    Args:
        config: MovieLens dataset configuration

    Returns:
        Tuple of (X, M) where X is the matrix and M is the mask
    """
    # Extract parameters with defaults
    size = config.get("size", "100k")
    min_ratings = config.get("min_ratings", 10)

    return load_movielens(size=size, min_ratings=min_ratings)
