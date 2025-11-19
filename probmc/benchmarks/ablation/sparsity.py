"""
Sparsity robustness: test with varying amounts of missing data.

This module provides functions to test how ProbMC performs as the
amount of missing data varies (10% to 90% missing).
"""

from typing import List

import numpy as np

from probmc.benchmarks.benchmark import Benchmark
from probmc.datasets.missingness import (
    create_mar_mask,
    create_mcar_mask,
    create_mnar_mask,
)


def get_sparsity_robustness(
    X_base: np.ndarray,
    structure_method: str = "linear",
    residual_method: str = "als",
    rank: int = 10,
    missing_ratios: List[float] = None,
    pattern: str = "mcar",
    n_repeats: int = 5,
) -> Benchmark:
    """
    Create sparsity robustness benchmark.

    Tests ProbMC with different amounts of missing data to evaluate
    robustness to sparsity levels.

    Args:
        X_base: Base data matrix (fully observed)
        structure_method: Structure learner type ('linear', 'lightgbm', etc.)
        residual_method: Residual learner type ('als', 'pmf', etc.)
        rank: Latent factor rank (configurable per experiment)
        missing_ratios: Ratios to test (default: [0.1, 0.3, 0.5, 0.7, 0.9])
        pattern: Missingness pattern ('mcar', 'mar', 'mnar')
        n_repeats: Number of repeats per configuration

    Returns:
        Benchmark instance ready to run

    Example:
        from probmc.benchmarks.ablation import get_sparsity_robustness
        from probmc.datasets import generate_synthetic_data

        X, _ = generate_synthetic_data(n_rows=100, n_cols=100, rank=10, pattern='mcar')
        benchmark = get_sparsity_robustness(X_base=X)
        result = benchmark.run()
        print(result.comparison)
    """
    if missing_ratios is None:
        missing_ratios = [0.1, 0.3, 0.5, 0.7, 0.9]

    experiments = []
    for ratio in missing_ratios:
        # Create mask using correct function based on pattern
        if pattern == "mcar":
            M = create_mcar_mask(X_base.shape, missing_ratio=ratio)
        elif pattern == "mar":
            M = create_mar_mask(X_base, missing_ratio=ratio)
        elif pattern == "mnar":
            M = create_mnar_mask(X_base, missing_ratio=ratio)
        else:
            raise ValueError(
                f"Unknown pattern: {pattern}. Must be 'mcar', 'mar', or 'mnar'"
            )

        experiments.append(
            {
                "structure": structure_method,
                "residual": residual_method,
                "dataset": (X_base, M),
                "rank": rank,
                "sparsity_level": ratio,
                "ablation_type": f"sparsity-{int(ratio*100)}pct",
                "category": "sparsity-robustness",
            }
        )

    return Benchmark(
        name=f"sparsity_robustness_{structure_method}_{residual_method}",
        experiments=experiments,
        n_repeats=n_repeats,
    )
