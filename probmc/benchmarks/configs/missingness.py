"""
Pre-configured missingness pattern benchmarks.

Provides convenience functions for common missingness comparison configurations.
"""

from typing import Tuple

import numpy as np

from probmc.benchmarks.benchmark import Benchmark
from probmc.benchmarks.missingness import get_pattern_comparison
from probmc.datasets.missingness import (
    create_mar_mask,
    create_mcar_mask,
    create_mnar_mask,
)


def get_quick_pattern_test(n_repeats: int = 2) -> Benchmark:
    """
    Quick pattern comparison with small synthetic data.

    Compares ProbMC variants (4 combinations) and baselines (mean_imputation, svd, nmf)
    across MCAR, MAR, and MNAR patterns to test robustness.

    Args:
        n_repeats: Number of repeats per pattern (default: 2)

    Returns:
        Benchmark with 50x50 matrices and specified repeats per pattern
    """
    from probmc.benchmarks.benchmark import Benchmark
    from probmc.datasets.synthetic import generate_synthetic_data

    # ProbMC variants (4 combinations)
    probmc_variants = [
        ("linear", "als"),
        ("linear", "svd"),
        ("lightgbm", "als"),
        ("lightgbm", "svd"),
    ]

    patterns = ["mcar", "mar", "mnar"]
    experiments = []
    rank = 10
    n_rows, n_cols = 50, 50
    missing_ratio = 0.3

    for pattern in patterns:
        # Generate synthetic data for this pattern
        X, M = generate_synthetic_data(
            n_rows=n_rows,
            n_cols=n_cols,
            rank=rank,
            pattern=pattern,
            missing_ratio=missing_ratio,
        )

        # Add all ProbMC variants
        for structure_method, residual_method in probmc_variants:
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

        # Add baseline methods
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
        name="pattern_comparison_all_variants",
        experiments=experiments,
        n_repeats=n_repeats,
    )


def get_full_pattern_comparison() -> Benchmark:
    """
    Full pattern comparison with realistic data size.

    Compares ProbMC and baselines across MCAR, MAR, and MNAR patterns.

    Returns:
        Benchmark with 100x100 matrices and 5 repeats per pattern

    Example:
        from probmc.benchmarks.configs.missingness import get_full_pattern_comparison

        benchmark = get_full_pattern_comparison()
        result = benchmark.run()
        print(result.comparison)
    """
    return get_pattern_comparison(
        n_rows=100, n_cols=100, n_repeats=5, include_baselines=True
    )


def get_missingness_real_data(
    dataset: Tuple[np.ndarray, np.ndarray],
    dataset_name: str = "custom",
    missing_ratio: float = 0.2,
    n_repeats: int = 2,
) -> Benchmark:
    """
    Missingness pattern comparison on real dataset.

    Applies MCAR, MAR, and MNAR patterns to a real dataset to test ProbMC's
    robustness to different missing data mechanisms on real-world data.

    Args:
        dataset: Tuple of (X, M) where X is the data matrix and M is the original mask
        dataset_name: Name of dataset for metadata
        missing_ratio: Additional missing ratio to apply (default: 0.2)
        n_repeats: Number of repeats per pattern (default: 2)

    Returns:
        Benchmark comparing ProbMC variants and baselines across missingness patterns

    Example:
        from probmc.datasets import load_movielens
        from probmc.benchmarks.configs.missingness import get_missingness_real_data

        X, M = load_movielens('100k')
        benchmark = get_missingness_real_data((X, M), dataset_name='movielens_100k')
        result = benchmark.run()
        print(result.comparison)
    """
    X, M_original = dataset

    # ProbMC variants (4 combinations)
    probmc_variants = [
        ("linear", "als"),
        ("linear", "svd"),
        ("lightgbm", "als"),
        ("lightgbm", "svd"),
    ]

    patterns = ["mcar", "mar", "mnar"]
    experiments = []
    rank = 10

    for pattern in patterns:
        # Create new mask with specified missingness pattern
        if pattern == "mcar":
            M_new = create_mcar_mask(X.shape, missing_ratio, random_state=42)
        elif pattern == "mar":
            M_new = create_mar_mask(X, missing_ratio, random_state=42)
        elif pattern == "mnar":
            M_new = create_mnar_mask(X, missing_ratio, random_state=42)
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        # Preserve original observed entries where possible
        # (This ensures we're testing on realistic data structure)
        M_new = np.maximum(M_new, M_original)

        # Add all ProbMC variants
        for structure_method, residual_method in probmc_variants:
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

        # Add baseline methods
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
        name=f"missingness_real_{dataset_name}",
        experiments=experiments,
        n_repeats=n_repeats,
    )
