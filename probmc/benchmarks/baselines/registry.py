"""
Baseline registry - single source of truth for all baseline methods.

To add a new baseline:
1. Implement the baseline class in the appropriate category directory
2. Add one line to this registry: "method_name": ("module.path", "ClassName")
"""

import importlib
from typing import Dict, Tuple, Type

from probmc.benchmarks.baselines.base import Baseline

# Registry: method_name -> (module_path, class_name)
_BASELINE_REGISTRY: Dict[str, Tuple[str, str]] = {
    # Bias models
    "global_mean": (
        "probmc.benchmarks.baselines.bias.global_mean",
        "GlobalMeanBaseline",
    ),
    "bias_only": ("probmc.benchmarks.baselines.bias.bias_only", "BiasOnlyBaseline"),
    # Latent factor models
    "biased_mf": (
        "probmc.benchmarks.baselines.latent_factor.biased_mf",
        "BiasedMFBaseline",
    ),
    "als": ("probmc.benchmarks.baselines.latent_factor.als", "ALSBaseline"),
    "nmf": ("probmc.benchmarks.baselines.latent_factor.nmf", "NMFBaseline"),
    "mf_ips": ("probmc.benchmarks.baselines.latent_factor.mf_ips", "MFIPSBaseline"),
    # Neighborhood
    "item_knn": (
        "probmc.benchmarks.baselines.neighborhood.item_knn",
        "ItemKNNBaseline",
    ),
    "user_knn": (
        "probmc.benchmarks.baselines.neighborhood.user_knn",
        "UserKNNBaseline",
    ),
    # Nuclear norm
    "softimpute": (
        "probmc.benchmarks.baselines.nuclear.softimpute",
        "SoftImputeBaseline",
    ),
    # Neural
    "neumf": ("probmc.benchmarks.baselines.neural.neumf", "NeuMFBaseline"),
    # Probabilistic
    "pmf": ("probmc.benchmarks.baselines.probabilistic.pmf", "PMFBaseline"),
    "bpmf": ("probmc.benchmarks.baselines.probabilistic.bpmf", "BPMFBaseline"),
}


def get_baseline_class(method: str) -> Type[Baseline]:
    """
    Get baseline class from registry.

    Args:
        method: Baseline method name

    Returns:
        Baseline class

    Raises:
        ValueError: If method not in registry
    """
    if method not in _BASELINE_REGISTRY:
        available = ", ".join(sorted(_BASELINE_REGISTRY.keys()))
        raise ValueError(
            f"Unknown baseline method: '{method}'\n" f"Available methods: {available}"
        )

    module_path, class_name = _BASELINE_REGISTRY[method]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def list_baselines() -> list[str]:
    """List all registered baseline methods."""
    return sorted(_BASELINE_REGISTRY.keys())


__all__ = ["get_baseline_class", "list_baselines"]
