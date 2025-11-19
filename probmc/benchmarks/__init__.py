"""
Benchmark module for academic evaluation.

This module provides tools for running and comparing matrix completion methods
through the Benchmark class, which orchestrates multiple experiments.
"""

from probmc.benchmarks.benchmark import Benchmark, BenchmarkResult
from probmc.benchmarks.registry import (
    BenchmarkRegistry,
    BenchmarkType,
    get_registry,
    load_dataset_for_benchmark,
    run_benchmark,
)

__all__ = [
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkRegistry",
    "BenchmarkType",
    "get_registry",
    "load_dataset_for_benchmark",
    "run_benchmark",
]
