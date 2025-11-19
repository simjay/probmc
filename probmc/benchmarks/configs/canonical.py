"""
Canonical baseline benchmark configuration.

Foundational academic baselines (Tier 1):
- Nuclear Norm Minimization (SoftImpute)
- Standard ALS
- Probabilistic Matrix Factorization (PMF)
- Nonnegative Matrix Factorization (NMF)
- ProbMC (our method)

Reference: These are the methods every matrix completion paper compares against.
"""

from typing import List, Optional, Tuple

import numpy as np

from probmc.benchmarks.benchmark import Benchmark
from probmc.experiments import Experiment


def _select_best_rank(
    dataset: Tuple[np.ndarray, np.ndarray],
    ranks: List[int],
) -> Tuple[dict, List[Tuple[int, float]]]:
    """
    Run a lightweight rank sweep for the linear + ALS configuration.

    Args:
        dataset: Tuple of (X, M)
        ranks: Candidate ranks to evaluate

    Returns:
        A tuple containing the best configuration dictionary and a list of
        (rank, rmse) pairs for reporting.
    """
    X, M = dataset
    if X.size == 0 or M.size == 0:
        raise ValueError("Dataset must be non-empty for rank sweep")

    sweep_results: List[Tuple[int, float]] = []
    best_rank: Optional[int] = None
    best_rmse = float("inf")

    for rank in ranks:
        experiment = Experiment(
            structure_method="linear",
            residual_method="als",
            dataset=dataset,
            settings={"rank": rank},
            metadata={"selection": "rank_sweep"},
            name=f"probmc-linear-als-r{rank}",
            random_state=42,
        )
        result = experiment.run()
        rmse = float(result.metrics.get("rmse", np.inf))
        sweep_results.append((rank, rmse))

        if rmse < best_rmse:
            best_rmse = rmse
            best_rank = rank

    if best_rank is None:
        raise RuntimeError("Rank sweep failed to evaluate any configuration")

    best_config = {"structure": "linear", "residual": "als", "rank": best_rank}
    return best_config, sweep_results


def get_canonical_benchmark(
    dataset: Tuple[np.ndarray, np.ndarray],
    dataset_name: str = "custom",
    optimize_probmc: bool = False,
    n_repeats: int = 10,
    include_industrial: bool = False,
) -> Benchmark:
    """
    Get canonical baseline benchmark.

    Compares ProbMC against foundational academic methods and optionally
    industrial-scale baselines (implicit ALS) for larger datasets.

    Args:
        dataset: Tuple of (X, M) to benchmark on
        dataset_name: Name of dataset for metadata
        optimize_probmc: If True, run hyperparameter search for ProbMC
        n_repeats: Number of repeats per method
        include_industrial: If True, include implicit ALS baseline (for large datasets)

    Returns:
        Benchmark configured with canonical baselines

    Example:
        from probmc.datasets import load_movielens
        from probmc.benchmarks.configs import get_canonical_benchmark

        X, M = load_movielens('100k', min_ratings=10)

        benchmark = get_canonical_benchmark(
            dataset=(X, M),
            dataset_name='movielens_100k',
            optimize_probmc=True,
            n_repeats=10
        )

        result = benchmark.run()
        print(result.comparison)
    """

    # Determine best ProbMC configuration (for rank selection only)
    if optimize_probmc:
        print("Running rank sweep for ProbMC (linear + ALS)...")
        probmc_config, selection = _select_best_rank(
            dataset=dataset,
            ranks=[5, 10, 15, 20],
        )
        print("\nRank sweep results (RMSE):")
        for rank, rmse in selection:
            print(f"  rank={rank:>2} → {rmse:.4f}")
        print(f"\n✓ Best ProbMC rank: {probmc_config['rank']}")
        print("  (Using this rank for all 4 ProbMC variants)")
        print()
    else:
        # Use default rank (will be used for all 4 ProbMC variants)
        probmc_config = {"rank": 10}

    # Build experiment list
    experiments = []

    # Baseline methods (academic)
    baseline_methods = [
        {"method": "softimpute", "rank": 10},
        {"method": "mean_imputation"},
        {"method": "svd", "rank": 10},
        {"method": "nmf", "rank": 10},
    ]

    for baseline_config in baseline_methods:
        experiments.append(
            {
                **baseline_config,
                "dataset": dataset,
                "category": "rank_based",  # All these are rank-based methods
            }
        )

    # Add industrial baseline (implicit ALS) for larger datasets
    if include_industrial:
        try:
            import implicit  # noqa: F401

            # Use higher rank for implicit ALS (standard for large-scale)
            implicit_rank = 80 if probmc_config.get("rank", 10) >= 20 else 40
            experiments.append(
                {
                    "method": "implicit_als",
                    "rank": implicit_rank,
                    "iterations": 20,
                    "regularization": 0.05,
                    "alpha": 40.0,
                    "use_gpu": False,
                    "dataset": dataset,
                    "category": "industrial",
                }
            )
        except ImportError:
            print(
                "Warning: implicit library not available. "
                "Skipping implicit ALS baseline."
            )
            print("  Install with: pip install probmc[baselines-industrial]")

    # ProbMC variants (4 combinations)
    probmc_variants = [
        {
            "structure": "linear",
            "residual": "als",
            "rank": probmc_config.get("rank", 10),
        },
        {
            "structure": "linear",
            "residual": "svd",
            "rank": probmc_config.get("rank", 10),
        },
        {
            "structure": "lightgbm",
            "residual": "als",
            "rank": probmc_config.get("rank", 10),
        },
        {
            "structure": "lightgbm",
            "residual": "svd",
            "rank": probmc_config.get("rank", 10),
        },
    ]

    for variant in probmc_variants:
        experiments.append({**variant, "dataset": dataset, "category": "probmc"})

    return Benchmark(
        name=f"canonical_{dataset_name}", experiments=experiments, n_repeats=n_repeats
    )
