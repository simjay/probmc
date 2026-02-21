"""Common utilities for benchmark suite building."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def get_baseline_params(config: Dict[str, Any], method: str) -> Dict:
    """Get baseline method parameters."""
    return config.get("baselines", {}).get(method, {}).copy()


def get_probmc_configs(
    benchmark_config: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    """Get ProbMC configurations.

    Looks for a ``"probmc"`` key on the per-benchmark config first.  If
    absent, falls back to the top-level ``"probmc"`` key in the full
    config file (mirrors how ``"baselines"`` works).
    """
    raw = benchmark_config.get("probmc")
    if raw is None and config is not None:
        raw = config.get("probmc", {})
    if raw is None:
        raw = {}
    if isinstance(raw, list):
        return [c.copy() for c in raw]
    return [raw.copy()]


def build_baseline_experiments(
    baseline_methods: List[str],
    config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    **extra_params: Any,
) -> List[Dict[str, Any]]:
    """
    Build experiments for all baseline methods.

    extra_params can include runtime (test_mask, estimate_variance) and metadata
    (missingness_type, corruption_type, corruption_ratio) for labeling/grouping.
    
    Args:
        baseline_methods: List of baseline method names
        config: Full benchmark configuration
        dataset: Tuple of (X, M) where X is data matrix and M is mask
        **extra_params: Additional parameters to add to each experiment
    
    Returns:
        List of experiment configuration dictionaries
    """
    experiments = []
    for method in baseline_methods:
        method_params = get_baseline_params(config, method)
        experiments.append({
            "method": method,
            "dataset": dataset,
            **method_params,
            **extra_params,
        })
    return experiments


def build_probmc_experiment(
    probmc_config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    **extra_params: Any,
) -> Dict[str, Any]:
    """
    Build ProbMC experiment configuration.

    extra_params can include runtime (test_mask, estimate_variance) and metadata
    (missingness_type, corruption_type, corruption_ratio) for labeling/grouping.

    Args:
        probmc_config: Single ProbMC config dict (from get_probmc_configs(benchmark_config))
        dataset: Tuple of (X, M) where X is data matrix and M is mask
        **extra_params: Additional parameters to add to the experiment

    Returns:
        Experiment configuration dictionary
    """
    structure = probmc_config.get("structure", "linear")
    residual = probmc_config.get("residual", "iterative_svd")
    rest = {k: v for k, v in probmc_config.items() if k not in ("structure", "residual")}
    return {
        "structure": structure,
        "residual": residual,
        "dataset": dataset,
        **rest,
        **extra_params,
    }


def build_all_probmc_experiments(
    benchmark_config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    config: Optional[Dict[str, Any]] = None,
    **extra_params: Any,
) -> List[Dict[str, Any]]:
    """
    Build ProbMC experiments for all configured ProbMC variants.

    Args:
        benchmark_config: Single benchmark entry from the config file.
        dataset: Tuple of (X, M).
        config: Full config dict (for top-level ``"probmc"`` fallback).
        **extra_params: Forwarded to each experiment builder.

    Returns:
        List of experiment configuration dicts.
    """
    pcs = get_probmc_configs(benchmark_config, config)
    out: List[Dict[str, Any]] = []
    for pc in pcs:
        out.append(build_probmc_experiment(pc, dataset, **extra_params))
    return out


__all__ = [
    "get_baseline_params",
    "get_probmc_configs",
    "build_baseline_experiments",
    "build_probmc_experiment",
    "build_all_probmc_experiments",
]
