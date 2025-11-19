"""
Component ablation: prove necessity of two-layer design.

This module provides functions to test whether both structure and residual
learners are necessary for optimal performance.
"""

from typing import Tuple

import numpy as np

from probmc.benchmarks.benchmark import Benchmark


def get_component_ablation(
    dataset: Tuple[np.ndarray, np.ndarray],
    structure_method: str = "linear",
    residual_method: str = "als",
    rank: int = 10,
    n_repeats: int = 5,
) -> Benchmark:
    """
    Create component ablation benchmark.

    Tests three variants to prove necessity of two-layer design:
    1. Full model (structure + residual)
    2. Structure only (residual = None)
    3. Residual only (structure = None)

    Args:
        dataset: Tuple of (X, M) where X is data matrix, M is mask
        structure_method: Structure learner type ('linear', 'lightgbm', etc.)
        residual_method: Residual learner type ('als', 'pmf', etc.)
        rank: Latent factor rank
        n_repeats: Number of repeats per configuration

    Returns:
        Benchmark instance ready to run

    Example:
        from probmc.benchmarks.ablation import get_component_ablation
        from probmc.datasets import load_movielens

        X, M = load_movielens('100k')
        benchmark = get_component_ablation(dataset=(X, M))
        result = benchmark.run()
        print(result.comparison)
    """
    experiments = [
        # Full model
        {
            "structure": structure_method,
            "residual": residual_method,
            "dataset": dataset,
            "rank": rank,
            "ablation_type": "full",
            "category": "ablation",
        },
        # Structure only (residual = None)
        {
            "structure": structure_method,
            "residual": None,
            "dataset": dataset,
            "rank": rank,
            "ablation_type": "structure-only",
            "category": "ablation",
        },
        # Residual only (structure = None)
        {
            "structure": None,
            "residual": residual_method,
            "dataset": dataset,
            "rank": rank,
            "ablation_type": "residual-only",
            "category": "ablation",
        },
    ]

    return Benchmark(
        name=f"component_ablation_{structure_method}_{residual_method}",
        experiments=experiments,
        n_repeats=n_repeats,
    )
