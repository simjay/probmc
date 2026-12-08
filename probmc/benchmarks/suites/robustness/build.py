"""Robustness suite experiment builder."""

from typing import Any, Dict, List, Tuple

import numpy as np

from probmc.benchmarks.suites.common import (
    build_all_probmc_experiments,
    build_baseline_experiments,
)
from probmc.benchmarks.suites.robustness.corruptions import inject_corruption


def build_experiments(
    benchmark_config: Dict[str, Any],
    config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Build experiments for robustness suite."""
    corruption_type = benchmark_config.get("corruption_type")
    corruption_ratios = benchmark_config.get("corruption_ratios", [0.1])
    baseline_methods = benchmark_config.get("baseline_methods", [])

    if not corruption_type:
        raise ValueError("robustness benchmarks require 'corruption_type' in config")

    estimate_variance = benchmark_config.get("estimate_variance", False)

    experiments = []
    X_original, M_original = dataset

    for corruption_ratio in corruption_ratios:
        X_corrupted, _ = inject_corruption(
            X_original.copy(),
            M_original.copy(),
            corruption_ratio=corruption_ratio,
            corruption_type=corruption_type,
            random_state=random_state,
        )
        corrupted_dataset = (X_corrupted, M_original)

        extra = {
            "corruption_ratio": corruption_ratio,
            "corruption_type": corruption_type,
        }
        if estimate_variance:
            extra["estimate_variance"] = True
        experiments.extend(
            build_baseline_experiments(
                baseline_methods,
                config,
                corrupted_dataset,
                **extra,
            )
        )
        experiments.extend(
            build_all_probmc_experiments(
                benchmark_config, corrupted_dataset, config=config, **extra
            )
        )
    return experiments
