"""
Rank sensitivity analysis.

This module provides functions to test how ProbMC performance varies
with different latent factor ranks.
"""

from typing import List, Tuple

import numpy as np

from probmc.benchmarks.benchmark import Benchmark


def get_rank_sensitivity(
    dataset: Tuple[np.ndarray, np.ndarray],
    structure_method: str = "linear",
    residual_method: str = "als",
    ranks: List[int] = None,
    n_repeats: int = 5,
) -> Benchmark:
    """
    Create rank sensitivity benchmark.

    Tests ProbMC performance across different latent factor ranks
    to find optimal dimensionality.

    Args:
        dataset: Tuple of (X, M) where X is data matrix, M is mask
        structure_method: Structure learner type ('linear', 'lightgbm', etc.)
        residual_method: Residual learner type ('als', 'pmf', etc.)
        ranks: List of ranks to test (default: [5, 10, 20, 30, 50])
        n_repeats: Number of repeats per configuration

    Returns:
        Benchmark instance ready to run

    Example:
        from probmc.benchmarks.ablation import get_rank_sensitivity
        from probmc.datasets import load_movielens

        X, M = load_movielens('100k')
        benchmark = get_rank_sensitivity(dataset=(X, M))
        result = benchmark.run()
        print(result.comparison)
    """
    if ranks is None:
        ranks = [5, 10, 20, 30, 50]

    experiments = [
        {
            "structure": structure_method,
            "residual": residual_method,
            "dataset": dataset,
            "rank": rank,
            "ablation_type": f"rank-{rank}",
            "category": "rank-sensitivity",
        }
        for rank in ranks
    ]

    return Benchmark(
        name=f"rank_sensitivity_{structure_method}_{residual_method}",
        experiments=experiments,
        n_repeats=n_repeats,
    )
