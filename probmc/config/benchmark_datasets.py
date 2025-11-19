"""
Central configuration for benchmark datasets used in paper runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from probmc.datasets import load_movielens, load_netflix


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    description: str
    loader: str
    size: str
    min_ratings: int
    required_files: Tuple[str, ...] = ()


DATASETS: Dict[str, DatasetConfig] = {
    "canonical": DatasetConfig(
        name="MovieLens 100K",
        description="Primary dataset for canonical benchmark",
        loader="movielens",
        size="100k",
        min_ratings=10,
        required_files=("ratings.csv",),
    ),
    "ablation": DatasetConfig(
        name="MovieLens 1M",
        description="Component ablation on larger dataset",
        loader="movielens",
        size="1m",
        min_ratings=20,
        required_files=("ratings.dat",),
    ),
    "scalability": DatasetConfig(
        name="MovieLens 1M",
        description=(
            "Used by canonical benchmark for large datasets "
            "(includes implicit ALS baseline)"
        ),
        loader="movielens",
        size="1m",
        min_ratings=20,
        required_files=("ratings.dat",),
    ),
    "scalability_netflix": DatasetConfig(
        name="Netflix Prize (subset)",
        description=(
            "Optional large-scale comparison using Netflix data "
            "(used by canonical benchmark)"
        ),
        loader="netflix",
        size="full",
        min_ratings=50,
        required_files=("combined_data_1.txt", "movie_titles.csv"),
    ),
}


DATA_DIR_HINTS: Dict[str, str] = {
    "movielens": "data/movielens",
    "netflix": "data/netflix",
}


def list_available_suites() -> Tuple[str, ...]:
    return tuple(DATASETS.keys()) + ("missingness",)


def get_dataset_config(suite: str) -> DatasetConfig:
    try:
        return DATASETS[suite]
    except KeyError:
        raise ValueError(
            f"No dataset configuration for suite '{suite}'. "
            f"Available: {list(DATASETS.keys())}"
        )


def _validate_dataset_files(loader: str, required: Tuple[str, ...]) -> None:
    if not required:
        return
    base_dir = Path(DATA_DIR_HINTS.get(loader, "data"))
    missing = [filename for filename in required if not any(base_dir.rglob(filename))]
    if missing:
        files_list = "\n  - ".join(missing)
        raise FileNotFoundError(
            f"Required dataset files missing for loader '{loader}'.\n"
            f"Searched under: {base_dir.resolve()}\n"
            f"Missing files:\n  - {files_list}\n"
            "Please run `make download-data` or place the dataset files manually."
        )


def load_dataset_for_suite(suite: str) -> Tuple[np.ndarray, np.ndarray]:
    if suite == "missingness":
        raise ValueError("Missingness suite generates synthetic data on demand.")

    config = get_dataset_config(suite)
    _validate_dataset_files(config.loader, config.required_files)

    if config.loader == "movielens":
        return load_movielens(size=config.size, min_ratings=config.min_ratings)
    if config.loader == "netflix":
        return load_netflix(min_ratings=config.min_ratings)

    raise ValueError(f"Unknown loader '{config.loader}' for suite '{suite}'.")
