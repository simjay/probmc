"""
Baseline implementations for ProbMC benchmarking.

This module provides implementations of standard baseline methods for
matrix completion to compare against ProbMC performance.
"""

from probmc.benchmarks.baselines.sklearn_baselines import (
    MeanImputationBaseline,
    SVDBaseline,
    NMFBaseline,
)
from probmc.benchmarks.baselines.factory import (
    get_baseline_method,
    check_baseline_availability,
    print_baseline_availability,
)

__all__ = [
    "MeanImputationBaseline",
    "SVDBaseline",
    "NMFBaseline",
    "get_baseline_method",
    "check_baseline_availability",
    "print_baseline_availability",
]
