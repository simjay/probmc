"""
Baseline methods for matrix completion benchmarks.
"""

from probmc.benchmarks.baselines.base import Baseline
from probmc.benchmarks.baselines.registry import get_baseline_class, list_baselines

__all__ = ["get_baseline_class", "list_baselines", "Baseline"]
