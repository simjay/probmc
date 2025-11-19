"""
Missing data pattern comparison for ProbMC.

This module provides benchmarks to compare ProbMC performance across
different missing data mechanisms (MCAR, MAR, MNAR).
"""

from probmc.benchmarks.missingness.patterns import (
    get_pattern_comparison,
    get_pattern_comparison_real_data,
)

__all__ = [
    "get_pattern_comparison",
    "get_pattern_comparison_real_data",
]
