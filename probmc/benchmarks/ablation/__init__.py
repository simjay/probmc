"""
Ablation studies for ProbMC architecture.

This module provides pre-configured benchmarks for ablation studies:
- Component ablation: necessity of structure vs residual layers
- Rank sensitivity: optimal latent dimensionality
- Sparsity robustness: performance with varying missing data amounts
"""

from probmc.benchmarks.ablation.component import get_component_ablation
from probmc.benchmarks.ablation.rank import get_rank_sensitivity
from probmc.benchmarks.ablation.sparsity import get_sparsity_robustness

__all__ = [
    "get_component_ablation",
    "get_rank_sensitivity",
    "get_sparsity_robustness",
]
