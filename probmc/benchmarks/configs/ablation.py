"""
Pre-configured ablation benchmarks.

Provides convenience functions for common ablation study configurations.
"""

from typing import Dict, Tuple

import numpy as np

from probmc.benchmarks.ablation import (
    get_component_ablation,
    get_rank_sensitivity,
    get_sparsity_robustness,
)
from probmc.benchmarks.benchmark import Benchmark


def get_quick_ablation_test(
    dataset: Tuple[np.ndarray, np.ndarray], n_repeats: int = 2
) -> Benchmark:
    """
    Quick component ablation test with minimal repeats.

    Tests all 4 ProbMC variants (linear+als, linear+svd, lightgbm+als, lightgbm+svd)
    with full model, structure-only, and residual-only configurations.

    Args:
        dataset: Tuple of (X, M)
        n_repeats: Number of repeats per configuration (default: 2)

    Returns:
        Benchmark with specified number of repeats per configuration
    """
    from probmc.benchmarks.benchmark import Benchmark

    # ProbMC variants (4 combinations)
    probmc_variants = [
        ("linear", "als"),
        ("linear", "svd"),
        ("lightgbm", "als"),
        ("lightgbm", "svd"),
    ]

    experiments = []
    rank = 10

    for structure_method, residual_method in probmc_variants:
        # Full model
        experiments.append(
            {
                "structure": structure_method,
                "residual": residual_method,
                "dataset": dataset,
                "rank": rank,
                "ablation_type": "full",
                "category": "ablation",
            }
        )
        # Structure only
        experiments.append(
            {
                "structure": structure_method,
                "residual": None,
                "dataset": dataset,
                "rank": rank,
                "ablation_type": "structure-only",
                "category": "ablation",
            }
        )
        # Residual only
        experiments.append(
            {
                "structure": None,
                "residual": residual_method,
                "dataset": dataset,
                "rank": rank,
                "ablation_type": "residual-only",
                "category": "ablation",
            }
        )

    return Benchmark(
        name="component_ablation_all_variants",
        experiments=experiments,
        n_repeats=n_repeats,
    )


def get_full_ablation_suite(
    dataset: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, Benchmark]:
    """
    Complete ablation suite with all tests.

    Returns multiple Benchmark objects for component, rank, and sparsity tests.

    Args:
        dataset: Tuple of (X, M)

    Returns:
        Dictionary of benchmark names to Benchmark objects

    Example:
        from probmc.benchmarks.configs.ablation import get_full_ablation_suite
        from probmc.datasets import load_movielens

        X, M = load_movielens('100k')
        suite = get_full_ablation_suite(dataset=(X, M))

        # Run each benchmark
        results = {}
        for name, benchmark in suite.items():
            results[name] = benchmark.run()
    """
    return {
        "component": get_component_ablation(dataset=dataset, n_repeats=5),
        "rank": get_rank_sensitivity(dataset=dataset, n_repeats=5),
        "sparsity": get_sparsity_robustness(X_base=dataset[0], n_repeats=5),
    }
