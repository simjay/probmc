"""
Configuration package for ProbMC.

This package contains configuration modules for models.
"""

from probmc.config.model import get_default_config
from probmc.config.benchmark_datasets import (
    DATASETS as BENCHMARK_DATASETS,
    get_dataset_config as get_benchmark_dataset_config,
    list_available_suites as list_benchmark_suites,
)

__all__ = [
    "get_default_config",
    "BENCHMARK_DATASETS",
    "get_benchmark_dataset_config",
    "list_benchmark_suites",
]
