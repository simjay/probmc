"""
Unified benchmark registry and management system.

Provides a consistent interface for all benchmark types with standardized
entrypoints, dataset loading, execution, and output management.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import numpy as np

from probmc.benchmarks.benchmark import Benchmark, BenchmarkResult
from probmc.datasets import load_movielens

BenchmarkType = Literal["canonical", "ablation", "missingness"]


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark type."""

    name: str
    """Display name for the benchmark."""
    config_fn: Callable[..., Benchmark]
    """Function that creates the benchmark configuration."""
    default_dataset: Optional[str] = None
    """Default dataset to use (e.g., '100k', '1m', None for synthetic)."""
    requires_dataset: bool = True
    """Whether this benchmark requires a dataset."""
    default_n_repeats: int = 10
    """Default number of repeats."""
    description: str = ""
    """Description of what this benchmark tests."""


class BenchmarkRegistry:
    """Registry for all benchmark types with unified management."""

    def __init__(self):
        self._configs: Dict[BenchmarkType, BenchmarkConfig] = {}
        self._register_all()

    def _register_all(self) -> None:
        """Register all benchmark types."""
        from probmc.benchmarks.configs.ablation import get_quick_ablation_test
        from probmc.benchmarks.configs.canonical import get_canonical_benchmark
        from probmc.benchmarks.configs.missingness import get_quick_pattern_test

        # Canonical: Academic baselines (with optional industrial baseline
        # for large datasets)
        self.register(
            "canonical",
            BenchmarkConfig(
                name="Canonical Baselines",
                config_fn=get_canonical_benchmark,
                default_dataset="100k",
                requires_dataset=True,
                default_n_repeats=10,
                description=(
                    "Compare ProbMC against foundational academic methods "
                    "(SoftImpute, SVD, NMF, Mean Imputation) and optionally "
                    "industrial baselines (implicit ALS) for large datasets"
                ),
            ),
        )

        # Ablation: Component analysis
        self.register(
            "ablation",
            BenchmarkConfig(
                name="Component Ablation",
                config_fn=get_quick_ablation_test,
                default_dataset="1m",
                requires_dataset=True,
                default_n_repeats=2,
                description="Ablation study analyzing ProbMC component contributions",
            ),
        )

        # Missingness: Pattern comparison
        self.register(
            "missingness",
            BenchmarkConfig(
                name="Missingness Patterns",
                config_fn=get_quick_pattern_test,
                default_dataset=None,
                requires_dataset=False,
                default_n_repeats=2,
                description=(
                    "Compare ProbMC performance across missingness patterns "
                    "(MCAR, MAR, MNAR)"
                ),
            ),
        )

    def register(self, benchmark_type: BenchmarkType, config: BenchmarkConfig) -> None:
        """Register a benchmark type."""
        self._configs[benchmark_type] = config

    def get_config(self, benchmark_type: BenchmarkType) -> BenchmarkConfig:
        """Get configuration for a benchmark type."""
        if benchmark_type not in self._configs:
            available = ", ".join(self._configs.keys())
            raise ValueError(
                f"Unknown benchmark type: {benchmark_type}. Available: {available}"
            )
        return self._configs[benchmark_type]

    def list_types(self) -> list[BenchmarkType]:
        """List all registered benchmark types."""
        return list(self._configs.keys())

    def get_info(self, benchmark_type: BenchmarkType) -> Dict[str, Any]:
        """Get information about a benchmark type."""
        config = self.get_config(benchmark_type)
        return {
            "name": config.name,
            "description": config.description,
            "default_dataset": config.default_dataset,
            "requires_dataset": config.requires_dataset,
            "default_n_repeats": config.default_n_repeats,
        }


def load_dataset_for_benchmark(
    benchmark_type: BenchmarkType, dataset_name: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load appropriate dataset for a benchmark type.

    Args:
        benchmark_type: Type of benchmark
        dataset_name: Optional dataset name override (e.g., '100k', '1m')

    Returns:
        Tuple of (X, M) matrix and mask

    Raises:
        ValueError: If dataset is required but not provided
    """
    registry = BenchmarkRegistry()
    config = registry.get_config(benchmark_type)

    if not config.requires_dataset:
        # Missingness uses synthetic data, no loading needed
        return None, None

    # Use provided dataset or default
    dataset_to_load = dataset_name or config.default_dataset
    if dataset_to_load is None:
        raise ValueError(
            f"Benchmark '{benchmark_type}' requires a dataset but none was provided"
        )

    print(f"Loading MovieLens {dataset_to_load}...")
    X, M = load_movielens(dataset_to_load)
    return X, M


def run_benchmark(
    benchmark_type: BenchmarkType,
    output_dir: Optional[str] = None,
    dataset_name: Optional[str] = None,
    n_repeats: Optional[int] = None,
    **kwargs,
) -> BenchmarkResult:
    """
    Run a benchmark with unified management.

    This function provides a consistent interface for all benchmark types:
    - Loads appropriate datasets
    - Creates benchmark configuration
    - Runs benchmark
    - Saves results with standardized naming and directory structure

    Args:
        benchmark_type: Type of benchmark to run
        output_dir: Base output directory (default: results/benchmarks)
        dataset_name: Optional dataset override (e.g., '100k', '1m')
        n_repeats: Optional number of repeats override
        **kwargs: Additional arguments passed to benchmark config function

    Returns:
        BenchmarkResult with all results and comparisons

    Example:
        # Run canonical benchmark
        result = run_benchmark("canonical", output_dir="results/my_run")

        # Run ablation with custom dataset
        result = run_benchmark("ablation", dataset_name="1m", n_repeats=5)
    """
    registry = BenchmarkRegistry()
    config = registry.get_config(benchmark_type)

    # Load dataset if needed
    dataset = None
    dataset_display_name = None
    if config.requires_dataset:
        X, M = load_dataset_for_benchmark(benchmark_type, dataset_name)
        dataset = (X, M)
        dataset_display_name = dataset_name or config.default_dataset
    else:
        # Missingness uses synthetic data
        dataset_display_name = "synthetic"

    # Prepare output directory with timestamp
    if output_dir is None:
        output_dir = "results/benchmarks"

    base_dir = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    benchmark_dir = base_dir / benchmark_type / timestamp
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    # Note: benchmark name is set by the config function, we don't override it

    # Prepare config function arguments based on benchmark type
    config_kwargs = {**kwargs}

    if benchmark_type == "canonical":
        config_kwargs["dataset"] = dataset
        config_kwargs["dataset_name"] = dataset_display_name
        config_kwargs["n_repeats"] = n_repeats or config.default_n_repeats
        config_kwargs.setdefault("optimize_probmc", False)
        # Include industrial baseline (implicit ALS) for larger datasets (1m+)
        if dataset_display_name and dataset_display_name in ["1m", "10m", "netflix"]:
            config_kwargs["include_industrial"] = True
        else:
            config_kwargs["include_industrial"] = False
    elif benchmark_type == "ablation":
        config_kwargs["dataset"] = dataset
        config_kwargs["n_repeats"] = n_repeats or config.default_n_repeats
    elif benchmark_type == "missingness":
        config_kwargs["n_repeats"] = n_repeats or config.default_n_repeats

    # Create benchmark
    repeats_display = config_kwargs.get("n_repeats", config.default_n_repeats)
    print(f"\n{'='*60}")
    print(f"Running {config.name}")
    print(f"  Type: {benchmark_type}")
    print(f"  Dataset: {dataset_display_name}")
    print(f"  Repeats: {repeats_display}")
    print(f"{'='*60}\n")

    benchmark = config.config_fn(**config_kwargs)

    # Run benchmark
    result = benchmark.run(
        save_results=True,
        results_dir=str(benchmark_dir),
        use_test_split=True,
        test_ratio=0.2,
    )

    # Merge registry metadata into result metadata
    # Get actual n_repeats from benchmark or config
    actual_n_repeats = getattr(
        benchmark, "n_repeats", config_kwargs.get("n_repeats", config.default_n_repeats)
    )
    registry_metadata = {
        "benchmark_type": benchmark_type,
        "benchmark_name": config.name,
        "dataset": dataset_display_name,
        "n_repeats": actual_n_repeats,
        "timestamp": timestamp,
        "output_dir": str(benchmark_dir),
    }
    # Merge into result metadata and re-save
    result.metadata.update(registry_metadata)
    result_path = benchmark_dir / "result.json"
    result.save(str(result_path))

    # Print summary
    print(f"\n{'='*60}")
    print("✓ Benchmark complete!")
    print(f"  Results: {result_path}")
    print(f"{'='*60}\n")

    return result


# Global registry instance
_registry = BenchmarkRegistry()


def get_registry() -> BenchmarkRegistry:
    """Get the global benchmark registry."""
    return _registry
