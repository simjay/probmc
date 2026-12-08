"""Cold-start suite experiment builder."""

from typing import Any, Dict, List, Tuple

import numpy as np

from probmc.benchmarks.suites.cold_start.utils import (
    create_cold_item_split,
    create_cold_user_split,
    create_k_shot_split,
)
from probmc.benchmarks.suites.common import (
    build_all_probmc_experiments,
    build_baseline_experiments,
)


def build_experiments(
    benchmark_config: Dict[str, Any],
    config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Build experiments for cold-start suite."""
    split_type = benchmark_config.get("split_type")
    if not split_type:
        raise ValueError("cold_start benchmarks require 'split_type' in config")

    baseline_methods = benchmark_config.get("baseline_methods", [])
    X_original, M_original = dataset

    if split_type == "k_shot":
        split_by = benchmark_config.get("split_by", "user")
        k = benchmark_config.get("k", 5)
        _, train_mask, test_mask = create_k_shot_split(
            X_original, M_original, k=k, split_by=split_by, random_state=random_state
        )
    elif split_type == "cold_user":
        cold_ratio = benchmark_config.get("cold_ratio", 0.2)
        min_train_obs = benchmark_config.get("min_train_obs", 5)
        _, train_mask, test_mask = create_cold_user_split(
            X_original,
            M_original,
            cold_ratio=cold_ratio,
            min_train_obs=min_train_obs,
            random_state=random_state,
        )
    elif split_type == "cold_item":
        cold_ratio = benchmark_config.get("cold_ratio", 0.2)
        min_train_obs = benchmark_config.get("min_train_obs", 5)
        _, train_mask, test_mask = create_cold_item_split(
            X_original,
            M_original,
            cold_ratio=cold_ratio,
            min_train_obs=min_train_obs,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown split_type: {split_type}")

    split_dataset = (X_original, train_mask)

    estimate_variance = benchmark_config.get("estimate_variance", False)

    experiments: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {"test_mask": test_mask}
    if estimate_variance:
        extra["estimate_variance"] = True
    experiments.extend(
        build_baseline_experiments(baseline_methods, config, split_dataset, **extra)
    )
    experiments.extend(
        build_all_probmc_experiments(
            benchmark_config, split_dataset, config=config, **extra
        )
    )
    return experiments
