"""
Predefined benchmark configurations for academic paper.

Organized by evaluation tier:
- canonical: Foundational academic baselines (includes implicit ALS for large datasets)
- ablation: Component analysis
- missingness: Missing data pattern robustness
"""

from probmc.benchmarks.configs.canonical import get_canonical_benchmark

__all__ = [
    "get_canonical_benchmark",
]
