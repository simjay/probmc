"""
Missing data pattern comparison.

This module provides functions to compare ProbMC performance across
different missing data mechanisms (MCAR, MAR, MNAR).
"""

from typing import Optional

import numpy as np

from probmc.benchmarks.benchmark import Benchmark
from probmc.datasets.missingness import (
    create_mar_mask,
    create_mcar_mask,
    create_mnar_mask,
)
from probmc.datasets.synthetic import generate_synthetic_data


def get_pattern_comparison(
    n_rows: int = 100,
    n_cols: int = 100,
    rank: int = 10,
    missing_ratio: float = 0.3,
    structure_method: str = "linear",
    residual_method: str = "als",
    n_repeats: int = 5,
    include_baselines: bool = True,
) -> Benchmark:
    """
    Create missing pattern comparison benchmark.

    Compares ProbMC and baseline methods across MCAR, MAR, and MNAR patterns
    to test robustness to different missing data mechanisms.

    This benchmark tests how different methods perform when missingness
    follows different mechanisms, which is critical for real-world applications.

    Args:
        n_rows: Matrix rows
        n_cols: Matrix columns
        rank: Latent factor rank
        missing_ratio: Fraction of missing data (same for all patterns)
        structure_method: Structure learner type ('linear', 'lightgbm', etc.)
        residual_method: Residual learner type ('als', 'pmf', etc.)
        n_repeats: Number of repeats per pattern
        include_baselines: If True, include baseline methods for comparison

    Returns:
        Benchmark instance ready to run

    Example:
        from probmc.benchmarks.missingness import get_pattern_comparison

        benchmark = get_pattern_comparison(n_rows=100, n_cols=100)
        result = benchmark.run()
        print(result.comparison)
    """
    patterns = ["mcar", "mar", "mnar"]
    experiments = []

    for pattern in patterns:
        # Generate synthetic data for this pattern
        X, M = generate_synthetic_data(
            n_rows=n_rows,
            n_cols=n_cols,
            rank=rank,
            pattern=pattern,
            missing_ratio=missing_ratio,
        )

        # Add ProbMC experiment
        experiments.append(
            {
                "structure": structure_method,
                "residual": residual_method,
                "dataset": (X, M),
                "rank": rank,
                "pattern": pattern.upper(),
                "category": "probmc",
            }
        )

        # Add baseline methods for comparison
        if include_baselines:
            baseline_methods = [
                {"method": "mean_imputation", "pattern": pattern.upper()},
                {"method": "svd", "rank": rank, "pattern": pattern.upper()},
                {"method": "nmf", "rank": rank, "pattern": pattern.upper()},
            ]
            for baseline_config in baseline_methods:
                experiments.append(
                    {**baseline_config, "dataset": (X, M), "category": "baseline"}
                )

    return Benchmark(
        name=f"pattern_comparison_{structure_method}_{residual_method}",
        experiments=experiments,
        n_repeats=n_repeats,
    )


def get_pattern_comparison_real_data(
    X: np.ndarray,
    M_original: np.ndarray,
    missing_ratio: float = 0.3,
    structure_method: str = "linear",
    residual_method: str = "als",
    rank: int = 10,
    n_repeats: int = 5,
    include_baselines: bool = True,
    random_state: Optional[int] = None,
) -> Benchmark:
    """
    Create missing pattern comparison benchmark using real dataset.

    Applies different missingness patterns (MCAR, MAR, MNAR) to a real dataset
    to test ProbMC's robustness to missing data mechanisms on real-world data.

    Args:
        X: Real data matrix (will be used as ground truth)
        M_original: Original mask (observed entries)
        missing_ratio: Target proportion of additional missing entries
        structure_method: Structure learner type ('linear', 'lightgbm', etc.)
        residual_method: Residual learner type ('als', 'svd', etc.)
        rank: Latent factor rank
        n_repeats: Number of repeats per pattern
        include_baselines: If True, include baseline methods for comparison
        random_state: Random seed for reproducibility

    Returns:
        Benchmark instance ready to run

    Example:
        from probmc.datasets import load_movielens
        from probmc.benchmarks.missingness import get_pattern_comparison_real_data

        X, M = load_movielens('100k')
        benchmark = get_pattern_comparison_real_data(X, M, missing_ratio=0.2)
        result = benchmark.run()
        print(result.comparison)
    """
    patterns = ["mcar", "mar", "mnar"]
    experiments = []

    for pattern in patterns:
        # Create new mask with specified missingness pattern
        # We apply the pattern to the already-observed entries
        n_observed = M_original.sum()
        _ = int(n_observed * missing_ratio)

        if pattern == "mcar":
            # MCAR: Random additional missingness
            M_new = create_mcar_mask(X.shape, missing_ratio, random_state=random_state)
            # Preserve original observed entries where possible
            M_new = np.maximum(M_new, M_original)
        elif pattern == "mar":
            # MAR: Missingness depends on observed values
            M_new = create_mar_mask(X, missing_ratio, random_state=random_state)
            # Preserve original observed entries where possible
            M_new = np.maximum(M_new, M_original)
        elif pattern == "mnar":
            # MNAR: Missingness depends on missing values themselves
            M_new = create_mnar_mask(X, missing_ratio, random_state=random_state)
            # Preserve original observed entries where possible
            M_new = np.maximum(M_new, M_original)
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        # Add ProbMC experiment
        experiments.append(
            {
                "structure": structure_method,
                "residual": residual_method,
                "dataset": (X, M_new),
                "rank": rank,
                "pattern": pattern.upper(),
                "category": "probmc",
            }
        )

        # Add baseline methods for comparison
        if include_baselines:
            baseline_methods = [
                {"method": "mean_imputation", "pattern": pattern.upper()},
                {"method": "svd", "rank": rank, "pattern": pattern.upper()},
                {"method": "nmf", "rank": rank, "pattern": pattern.upper()},
            ]
            for baseline_config in baseline_methods:
                experiments.append(
                    {**baseline_config, "dataset": (X, M_new), "category": "baseline"}
                )

    return Benchmark(
        name=f"pattern_comparison_real_{structure_method}_{residual_method}",
        experiments=experiments,
        n_repeats=n_repeats,
    )
