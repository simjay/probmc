"""
Scalability baseline benchmarks.

Tests ProbMC's ability to scale to large datasets by comparing against
industrial-scale implicit ALS baseline.
"""

from typing import Dict, Optional, Tuple

import numpy as np

from probmc.benchmarks.benchmark import Benchmark


def get_large_scale_comparison(
    dataset: Tuple[np.ndarray, np.ndarray],
    dataset_name: str = "custom",
    n_repeats: int = 3,
    probmc_params: Optional[Dict] = None,
    implicit_params: Optional[Dict] = None,
) -> Benchmark:
    """
    Compare ProbMC against large-scale implicit ALS baseline (scalability test).

    Tests ProbMC's ability to scale to large datasets by comparing against
    the implicit library's optimized ALS implementation.

    Requires implicit library to be installed.
    """
    # Check for implicit library dependency
    try:
        import implicit  # noqa: F401
    except ImportError:
        raise ImportError(
            "implicit library is required for scalability benchmark. "
            "Install with: pip install probmc[baselines-industrial]"
        )

    # Default rank for all ProbMC variants
    default_rank = 40
    if probmc_params and "rank" in probmc_params:
        default_rank = probmc_params["rank"]

    implicit_defaults = {
        "method": "implicit_als",
        "rank": 80,
        "iterations": 20,
        "regularization": 0.05,
        "alpha": 40.0,
        "use_gpu": False,
        "category": "scalability",
    }
    implicit_config = {**implicit_defaults, **(implicit_params or {})}

    # ProbMC variants (4 combinations)
    probmc_variants = [
        {"structure": "linear", "residual": "als", "rank": default_rank},
        {"structure": "linear", "residual": "svd", "rank": default_rank},
        {"structure": "lightgbm", "residual": "als", "rank": default_rank},
        {"structure": "lightgbm", "residual": "svd", "rank": default_rank},
    ]

    experiments = []
    for variant in probmc_variants:
        experiments.append({**variant, "dataset": dataset, "category": "probmc"})

    experiments.append(
        {**implicit_config, "dataset": dataset, "category": "scalability"}
    )

    return Benchmark(
        name=f"scalability_{dataset_name}",
        experiments=experiments,
        n_repeats=n_repeats,
    )
