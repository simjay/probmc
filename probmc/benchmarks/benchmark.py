"""
Core Benchmark class for ProbMC.

A Benchmark is a collection of experiments that are run multiple times,
with results aggregated into comparison statistics.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from probmc.benchmarks.experiment import Experiment, ExperimentResult

# Metadata keys used for grouping in comparison DataFrame (must match Experiment metadata extract)
_METADATA_GROUP_COLS = [
    "category", "ablation_type", "pattern",
    "missingness_type", "corruption_type", "corruption_ratio",
]


@dataclass
class BenchmarkResult:
    """
    Result of running a benchmark.

    Attributes:
        name: Benchmark name
        results: List of individual experiment results
        comparison: DataFrame with aggregated metrics (mean, std, min, max) per method
        statistics: Dictionary with summary statistics (best method, improvements, etc.)
        metadata: Dictionary with benchmark configuration and metadata
    """

    name: str
    results: List[ExperimentResult]
    comparison: pd.DataFrame
    statistics: Dict[str, Any]
    metadata: Dict[str, Any]

    def get_best_method(self, metric: str = "layer1_rmse") -> str:
        """
        Get the best method based on a metric.

        Args:
            metric: Metric to use for ranking (default: 'layer1_rmse').
                Uses namespaced layer keys from the three-layer runner.

        Returns:
            Method name with best (lowest) metric
        """
        mean_col = f"{metric}_mean"
        if mean_col not in self.comparison.columns:
            raise ValueError(
                f"Metric '{metric}' not found in comparison DataFrame. "
                f"Available: {[c for c in self.comparison.columns if c.endswith('_mean')]}"
            )
        best_idx = self.comparison[mean_col].idxmin()
        return self.comparison.loc[best_idx, "method"]


class Benchmark:
    """
    Collection of experiments that are run multiple times with aggregated results.

    Example::

        from probmc.benchmarks import Benchmark
        from probmc.benchmarks.datasets import load_movielens

        X, M = load_movielens('1m')

        experiments = [
            {
                'structure': {'method': 'linear', 'closed_form': True},
                'residual': {'method': 'iterative_svd', 'max_iter': 50},
                'rank': 10,
                'estimate_variance': True,
                'dataset': (X, M),
            },
            {'method': 'bpmf', 'rank': 10, 'estimate_variance': True, 'dataset': (X, M)},
        ]

        benchmark = Benchmark(name="my_benchmark", experiments=experiments, n_repeats=5)
        result = benchmark.run(save_results=True, results_dir="results/benchmark")
        print(result.comparison)
    """


    def __init__(
        self,
        name: str,
        experiments: List[Dict[str, Any]],
        n_repeats: int = 1,
        random_state: int = 42,
    ):
        """
        Initialize benchmark.

        Args:
            name: Benchmark name
            experiments: List of experiment config dicts
            n_repeats: Number of times to repeat each experiment
            random_state: Random seed for reproducibility
        """
        self.name = name
        self.experiments = experiments
        self.n_repeats = n_repeats
        self.random_state = random_state

    def run(
        self,
        save_results: bool = False,
        results_dir: Optional[str] = None,
    ) -> BenchmarkResult:
        """
        Run all experiments and aggregate results.

        Args:
            save_results: If True, save results to disk
            results_dir: Directory to save results (required if save_results=True)

        Returns:
            BenchmarkResult with aggregated metrics and statistics
        """
        # Run all experiments
        all_results: List[ExperimentResult] = []
        for exp_config in self.experiments:
            exp0 = Experiment.from_config(exp_config, random_state=self.random_state)
            display_name = exp0.name
            with tqdm(
                total=self.n_repeats, desc=display_name, unit="repeat"
            ) as pbar:
                for repeat_idx in range(self.n_repeats):
                    exp_random_state = self.random_state + repeat_idx
                    exp = Experiment.from_config(
                        exp_config, random_state=exp_random_state
                    )
                    if exp_config.get("_calibration"):
                        result = exp.run_calibration()
                    else:
                        result = exp.run()
                    all_results.append(result)
                    pbar.update(1)
            tqdm.write(f"{display_name} ({self.n_repeats} repeats) done")

        # Create comparison DataFrame
        comparison_df = self._create_comparison_df(all_results)

        # Compute statistics
        statistics = self._compute_statistics(comparison_df, all_results)

        # Create metadata
        metadata = {
            "benchmark_name": self.name,
            "n_experiments": len(self.experiments),
            "n_repeats": self.n_repeats,
            "total_runs": len(all_results),
            "random_state": self.random_state,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        }

        result = BenchmarkResult(
            name=self.name,
            results=all_results,
            comparison=comparison_df,
            statistics=statistics,
            metadata=metadata,
        )

        # Save if requested
        if save_results:
            if results_dir is None:
                raise ValueError("results_dir must be provided when save_results=True")
            self._save_results(result, results_dir)

        return result

    def _create_comparison_df(
        self, results: List[ExperimentResult]
    ) -> pd.DataFrame:
        """
        Create comparison DataFrame with aggregated metrics.

        Aggregates results by method name, computing mean, std, min, max for each metric.

        Args:
            results: List of experiment results

        Returns:
            DataFrame with one row per method, columns for each metric with _mean, _std, _min, _max suffixes
        """
        # Collect all metrics and metadata into rows
        rows = []
        for result in results:
            method_name = result.metadata.get("name", "unknown")
            row = {"method": method_name}

            # Add all metrics
            for metric_name, metric_value in result.metrics.items():
                row[metric_name] = metric_value

            # Add performance metrics
            for perf_name, perf_value in result.performance.items():
                row[perf_name] = perf_value

            # Add metadata fields that might be useful for grouping
            for meta_key in _METADATA_GROUP_COLS:
                if meta_key in result.metadata:
                    row[meta_key] = result.metadata[meta_key]

            rows.append(row)

        df = pd.DataFrame(rows)

        # Group by method and aggregate
        group_cols = ["method"]
        for col in _METADATA_GROUP_COLS:
            if col in df.columns:
                group_cols.append(col)

        # Separate numeric columns from non-numeric
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in df.columns if col not in numeric_cols]

        # Group and aggregate numeric columns
        agg_dict = {}
        for col in numeric_cols:
            if col not in group_cols:
                agg_dict[col] = ["mean", "std", "min", "max"]

        # Take first value for non-numeric columns (they should be the same within a group)
        for col in non_numeric_cols:
            if col not in group_cols:
                agg_dict[col] = "first"

        grouped = df.groupby(group_cols, as_index=False).agg(agg_dict)

        # Flatten column names: metric_mean, metric_std, etc.
        grouped.columns = [
            "_".join(col).strip("_") if isinstance(col, tuple) else col
            for col in grouped.columns.values
        ]

        return grouped

    def _compute_statistics(
        self, comparison_df: pd.DataFrame, results: List[ExperimentResult]
    ) -> Dict[str, Any]:
        """
        Compute summary statistics from benchmark results.

        Uses layer-namespaced metric keys from the three-layer runner:
        layer1_rmse, layer1_mae for prediction; layer3_2_cal_err for
        conformal calibration, etc.
        """
        stats = {}

        # Layer 1: best prediction accuracy
        for metric in ["layer1_rmse", "layer1_mae"]:
            mean_col = f"{metric}_mean"
            if mean_col in comparison_df.columns:
                best_idx = comparison_df[mean_col].idxmin()
                best_method = comparison_df.loc[best_idx, "method"]
                best_value = comparison_df.loc[best_idx, mean_col]
                stats[f"best_{metric}"] = float(best_value)
                stats[f"best_method_{metric}"] = best_method

        # Layer 3-2: best conformal calibration error
        cal_col = "layer3_2_cal_err_mean"
        if cal_col in comparison_df.columns:
            best_idx = comparison_df[cal_col].idxmin()
            stats["best_layer3_2_cal_err"] = float(comparison_df.loc[best_idx, cal_col])
            stats["best_method_layer3_2_cal_err"] = comparison_df.loc[best_idx, "method"]

        # Compute PMC vs baseline improvement on Layer 1 RMSE
        rmse_col = "layer1_rmse_mean"
        if rmse_col in comparison_df.columns and "category" in comparison_df.columns:
            probmc_methods = comparison_df[comparison_df["category"] == "probmc"]
            baseline_methods = comparison_df[comparison_df["category"] == "baseline"]

            if not probmc_methods.empty and not baseline_methods.empty:
                best_probmc = probmc_methods[rmse_col].min()
                best_baseline = baseline_methods[rmse_col].min()
                if best_baseline > 0:
                    improvement = ((best_baseline - best_probmc) / best_baseline) * 100
                    stats["improvement_pct"] = float(improvement)

        return stats

    def _save_results(self, result: BenchmarkResult, results_dir: str) -> None:
        """
        Save benchmark results to disk.

        Args:
            result: BenchmarkResult to save
            results_dir: Directory to save results
        """
        results_path = Path(results_dir)
        results_path.mkdir(parents=True, exist_ok=True)

        comparison_path = results_path / "comparison.csv"
        result.comparison.to_csv(comparison_path, index=False)

        metadata_dict = {
            "name": result.name,
            "statistics": result.statistics,
            "metadata": result.metadata,
        }
        metadata_path = results_path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata_dict, f, indent=2)

    @staticmethod
    def load_dataset(dataset_config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load dataset using existing loaders from probmc.benchmarks.datasets.

        Args:
            dataset_config: Dataset configuration dictionary with 'type' key

        Returns:
            Tuple of (X, M) where X is the ratings matrix and M is the binary mask
        """
        dataset_type = dataset_config.get("type")
        
        if dataset_type == "movielens":
            from probmc.benchmarks.datasets import load_movielens
            return load_movielens(dataset_config["name"])
        
        elif dataset_type == "coat":
            from probmc.benchmarks.datasets import load_coat_combined
            return load_coat_combined()
        
        elif dataset_type == "yahoo_r3":
            from probmc.benchmarks.datasets import load_yahoo_r3
            split = dataset_config.get("split", "combined")
            return load_yahoo_r3(split=split)
        
        else:
            raise ValueError(f"Unknown dataset type: '{dataset_type}'")

    @staticmethod
    def load_dataset_train_test(
        dataset_config: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load dataset with natural train/test split (for MNAR evaluation).

        Only supported for datasets that ship separate biased-train and
        unbiased-test matrices (Coat, Yahoo R3).

        Args:
            dataset_config: Dataset configuration dictionary with 'type' key

        Returns:
            Tuple of (X_train, M_train, X_test, M_test)
        """
        dataset_type = dataset_config.get("type")

        if dataset_type == "coat":
            from probmc.benchmarks.datasets import load_coat
            return load_coat()

        elif dataset_type == "yahoo_r3":
            from probmc.benchmarks.datasets import load_yahoo_r3_train_test
            return load_yahoo_r3_train_test()

        else:
            raise ValueError(
                f"No natural train/test split for dataset type: '{dataset_type}'"
            )

    @classmethod
    def from_suite_config(
        cls,
        benchmark_type: str,
        n_repeats: int = 10,
        random_state: int = 42,
    ) -> "Benchmark":
        """
        Create benchmark from config files.

        Looks up *benchmark_type* across all config files (accuracy.json,
        uq.json) via :func:`get_config_for_benchmark`, reads the ``"suite"``
        field from the benchmark entry, and dispatches to the matching suite
        builder at ``probmc.benchmarks.suites.{suite}``.

        Args:
            benchmark_type: Type of benchmark (e.g., "missingness_mcar_movielens")
            n_repeats: Number of repeats
            random_state: Random seed

        Returns:
            Benchmark instance
        """
        from probmc.benchmarks.discovery import get_config_for_benchmark

        # Discover config file and benchmark entry
        _config_file, config, benchmark_config = get_config_for_benchmark(
            benchmark_type
        )

        # Determine suite from the benchmark config entry
        suite = benchmark_config.get("suite")
        if not suite:
            raise ValueError(
                f"Benchmark '{benchmark_type}' has no 'suite' field in config."
            )

        # Load dataset
        dataset_config = benchmark_config.get("dataset", {})
        dataset = cls.load_dataset(dataset_config)

        # Build experiments via suite module (dynamic dispatch)
        import importlib
        mod = importlib.import_module(f"probmc.benchmarks.suites.{suite}")
        experiments = mod.build_experiments(
            benchmark_config, config, dataset, random_state
        )

        return cls(
            name=benchmark_type,
            experiments=experiments,
            n_repeats=n_repeats,
            random_state=random_state,
        )

