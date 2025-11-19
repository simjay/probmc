"""
Core Benchmark class for academic paper evaluation.

A Benchmark is a collection of experiments with predefined comparisons.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from probmc.experiments import BaselineExperiment, Experiment, ExperimentResult


@dataclass
class BenchmarkResult:
    """
    Result of running a benchmark (collection of experiments).

    Attributes:
        name: Benchmark name
        raw_results: List of ExperimentResult objects
        comparison: DataFrame with aggregated metrics
        metadata: Benchmark metadata
    """

    name: str
    results: List[ExperimentResult]
    comparison: pd.DataFrame
    statistics: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "results": [r.to_dict() for r in self.results],
            "comparison": self.comparison.to_dict(),
            "statistics": self.statistics,
            "metadata": self.metadata,
        }

    def save(self, filepath: str) -> None:
        """
        Save benchmark results to file.

        Args:
            filepath: Path to save results (JSON format)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def get_best_method(self, metric: str = "rmse") -> Dict[str, Any]:
        """
        Get best performing method.

        Args:
            metric: Metric to compare

        Returns:
            Dictionary with best method info
        """
        metric_col = f"{metric}_mean"
        if metric_col not in self.comparison.columns:
            raise ValueError(f"Metric {metric} not in comparison DataFrame")

        best_idx = self.comparison[metric_col].idxmin()
        best_row = self.comparison.loc[best_idx]

        return {
            "method": best_row["method"],
            metric: best_row[metric_col],
            f"{metric}_std": best_row.get(f"{metric}_std", 0.0),
        }


class Benchmark:
    """
    Benchmark: collection of experiments with predefined comparisons.

    Example::

        from probmc.benchmarks import Benchmark
        from probmc.datasets import load_movielens

        X, M = load_movielens('100k')

        benchmark = Benchmark(
            name="canonical_comparison",
            experiments=[
                {'structure': 'linear', 'residual': 'als', 'dataset': (X, M)},
                {'structure': 'lightgbm', 'residual': 'pmf', 'dataset': (X, M)},
                {'method': 'softimpute', 'dataset': (X, M)},
            ],
            n_repeats=5
        )

        result = benchmark.run()
        print(result.comparison)

    """

    def __init__(
        self,
        name: str,
        experiments: List[Dict[str, Any]],
        n_repeats: int = 5,
        random_state: int = 42,
    ):
        """
        Initialize benchmark.

        Args:
            name: Benchmark identifier
            experiments: List of experiment configurations
            n_repeats: Number of repeats per experiment (for statistical stability)
            random_state: Base random seed
        """
        self.name = name
        self.experiments = experiments
        self.n_repeats = n_repeats
        self.random_state = random_state

    def run(
        self,
        compute_statistics: bool = True,
        save_results: bool = False,
        results_dir: Optional[str] = None,
        use_test_split: bool = True,
        test_ratio: float = 0.2,
    ) -> BenchmarkResult:
        """
        Run all experiments in the benchmark.

        Args:
            compute_statistics: If True, compute statistical tests
            save_results: If True, save results to disk
            results_dir: Directory to save results
            use_test_split: If True, split observed entries into train/test sets
                and evaluate on test set (default: True)
            test_ratio: Fraction of observed entries to use for testing when
                use_test_split=True (default: 0.2)

        Returns:
            BenchmarkResult with all results and comparisons
        """
        print(f"Running benchmark: {self.name}")
        print(f"  {len(self.experiments)} experiments × {self.n_repeats} repeats")
        print("=" * 60)

        all_results = []

        for exp_idx, exp_config in enumerate(self.experiments):
            print(f"\n[{exp_idx+1}/{len(self.experiments)}] ", end="")

            # Run multiple repeats
            repeat_results = []
            for repeat in range(self.n_repeats):
                # Create experiment
                if "method" in exp_config:
                    # Baseline experiment
                    exp = self._create_baseline_experiment(exp_config, repeat)
                else:
                    # ProbMC experiment
                    exp = self._create_probmc_experiment(exp_config, repeat)

                # Run experiment
                result = exp.run(use_test_split=use_test_split, test_ratio=test_ratio)
                repeat_results.append(result)

            # Print summary
            method_name = self._get_method_name(exp_config)
            avg_rmse = np.mean([r.metrics["rmse"] for r in repeat_results])
            std_rmse = np.std([r.metrics["rmse"] for r in repeat_results])
            print(f"{method_name}: RMSE={avg_rmse:.4f} ± {std_rmse:.4f}")

            all_results.extend(repeat_results)

        # Create comparison DataFrame
        comparison_df = self._create_comparison_df(all_results)

        # Compute statistics if requested
        statistics = None
        if compute_statistics:
            statistics = self._compute_statistics(comparison_df)

        # Create result
        result = BenchmarkResult(
            name=self.name,
            results=all_results,
            comparison=comparison_df,
            statistics=statistics,
            metadata={
                "n_experiments": len(self.experiments),
                "n_repeats": self.n_repeats,
                "total_runs": len(all_results),
                "random_state": self.random_state,
            },
        )

        # Save if requested
        if save_results:
            if results_dir is None:
                results_dir = "results/benchmarks"

            save_path = Path(results_dir) / "result.json"
            result.save(save_path)
            print(f"\n✓ Results saved to: {save_path}")

        print(f"\n✓ Benchmark '{self.name}' complete!")

        return result

    def _create_probmc_experiment(
        self, config: Dict[str, Any], repeat_idx: int
    ) -> Experiment:
        """Create ProbMC experiment from config."""
        # Extract dataset
        dataset = config.get("dataset")
        if not isinstance(dataset, tuple):
            raise ValueError("dataset must be tuple of (X, M)")

        # Extract methods (can be None for ablation)
        structure = config.get("structure")
        residual = config.get("residual")

        # Extract settings
        settings = {
            "rank": config.get("rank", 10),
            "normalize": config.get("normalize", True),
            "fit_variance": config.get("fit_variance", False),
        }

        # Add other config params to settings
        for key in ["max_iter", "tol", "sigma_sq"]:
            if key in config:
                settings[key] = config[key]

        # Extract extra metadata (pattern, category, etc.)
        extra_metadata = {}
        for key in ["pattern", "category", "sparsity_level", "ablation_type"]:
            if key in config:
                extra_metadata[key] = config[key]

        return Experiment(
            structure_method=structure,
            residual_method=residual,
            dataset=dataset,
            settings=settings,
            metadata=extra_metadata,
            random_state=self.random_state + repeat_idx,
        )

    def _create_baseline_experiment(
        self, config: Dict[str, Any], repeat_idx: int
    ) -> BaselineExperiment:
        """Create baseline experiment from config."""
        # Extract dataset
        dataset = config.get("dataset")
        if not isinstance(dataset, tuple):
            raise ValueError("dataset must be tuple of (X, M)")

        method = config["method"]

        # Extract settings
        settings = {}
        for key in ["rank", "max_iters", "hidden_dim", "layers"]:
            if key in config:
                settings[key] = config[key]

        # Extract extra metadata (pattern, category, etc.)
        extra_metadata = {}
        for key in ["pattern", "category", "sparsity_level", "ablation_type"]:
            if key in config:
                extra_metadata[key] = config[key]

        return BaselineExperiment(
            method=method,
            dataset=dataset,
            settings=settings,
            metadata=extra_metadata,
            random_state=self.random_state + repeat_idx,
        )

    def _get_method_name(self, config: Dict[str, Any]) -> str:
        """Get readable method name from config."""
        if "method" in config:
            return config["method"]
        else:
            structure = config.get("structure")
            residual = config.get("residual")
            rank = config.get("rank", 10)

            # Handle None methods for ablation
            if structure is None and residual is None:
                return "empty"
            elif structure is None:
                return f"{residual}-only(r={rank})"
            elif residual is None:
                return f"{structure}-only"
            else:
                return f"{structure}+{residual}(r={rank})"

    def _create_comparison_df(self, results: List[ExperimentResult]) -> pd.DataFrame:
        """
        Create comparison DataFrame from results.

        Groups by method and computes mean/std across repeats.
        """
        # Extract data for DataFrame
        rows = []
        for result in results:
            row = {
                "method": result.metadata["name"],
                **result.metrics,
                **result.performance,
            }
            # Add all metadata fields for flexible grouping
            for key in ["pattern", "category", "sparsity_level", "ablation_type"]:
                if key in result.metadata:
                    row[key] = result.metadata[key]

            rows.append(row)

        df = pd.DataFrame(rows)

        # Flexible grouping based on available columns
        group_by = ["method"]
        for col in ["pattern", "category", "sparsity_level", "ablation_type"]:
            if col in df.columns and df[col].nunique() > 1:
                group_by.append(col)

        # Group by method (and other metadata) and compute statistics
        grouped = (
            df.groupby(group_by)
            .agg(
                {
                    "rmse": ["mean", "std", "min", "max"],
                    "mae": ["mean", "std", "min", "max"],
                    "train_time_s": ["mean", "std"],
                    "total_time_s": ["mean", "std"],
                    "peak_memory_mb": ["mean", "std"],
                }
            )
            .reset_index()
        )

        # Flatten column names
        grouped.columns = ["_".join(col).strip("_") for col in grouped.columns.values]

        # Sort by RMSE
        grouped = grouped.sort_values("rmse_mean")

        return grouped

    def _compute_statistics(self, comparison_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute statistical tests.

        Args:
            comparison_df: Comparison DataFrame

        Returns:
            Dictionary with statistical test results
        """
        # For now, just return summary statistics
        # Will be enhanced with significance tests later
        stats = {
            "best_method": comparison_df.iloc[0]["method"],
            "best_rmse": comparison_df.iloc[0]["rmse_mean"],
            "worst_rmse": comparison_df.iloc[-1]["rmse_mean"],
            "improvement_pct": (
                (
                    comparison_df.iloc[-1]["rmse_mean"]
                    - comparison_df.iloc[0]["rmse_mean"]
                )
                / comparison_df.iloc[-1]["rmse_mean"]
                * 100
            ),
        }

        return stats
