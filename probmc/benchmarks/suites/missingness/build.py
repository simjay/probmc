"""Missingness benchmark suite (Challenge 1)."""

from typing import Any, Dict, List, Tuple

import numpy as np

from probmc.benchmarks.suites.common import (
    build_all_probmc_experiments,
    build_baseline_experiments,
)
from probmc.benchmarks.suites.missingness.mar_generator import generate_mar_mask
from probmc.core import split_train_test


def build_experiments(
    benchmark_config: Dict[str, Any],
    config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Build experiments for missingness suite."""
    from probmc.benchmarks.benchmark import Benchmark

    baseline_methods = benchmark_config.get("baseline_methods", [])
    missingness_type = benchmark_config.get("missingness_type")
    dataset_config = benchmark_config.get("dataset", {})
    dataset_type = dataset_config.get("type")

    use_mar_real = missingness_type == "mar" and dataset_type == "movielens"
    use_mnar_natural = missingness_type == "mnar" and dataset_type in (
        "coat",
        "yahoo_r3",
    )

    estimate_variance = benchmark_config.get("estimate_variance", False)

    if use_mar_real:
        X_orig, M_orig = dataset
        test_ratio = benchmark_config.get("test_ratio", 0.2)
        mar_ratio = benchmark_config.get("mar_target_missing_ratio", 0.3)
        train_mask, test_mask = split_train_test(
            M_orig, test_ratio=test_ratio, random_state=random_state
        )
        train_mar = generate_mar_mask(
            train_mask,
            target_missing_ratio=mar_ratio,
            random_state=random_state,
        )
        dataset = (X_orig, train_mar)
        extra: Dict[str, Any] = {
            "missingness_type": missingness_type,
            "test_mask": test_mask,
        }
    elif use_mnar_natural:
        X_train, M_train, X_test, M_test = Benchmark.load_dataset_train_test(
            dataset_config
        )
        test_only = (M_test == 1) & (M_train == 0)
        X_data = X_train.copy()
        X_data[test_only] = X_test[test_only]
        dataset = (X_data, M_train)
        extra = {
            "missingness_type": missingness_type,
            "test_mask": test_only.astype(np.int8),
        }
    else:
        extra = {"missingness_type": missingness_type}

    if estimate_variance:
        extra["estimate_variance"] = True

    experiments: List[Dict[str, Any]] = []
    experiments.extend(
        build_baseline_experiments(baseline_methods, config, dataset, **extra)
    )
    experiments.extend(
        build_all_probmc_experiments(benchmark_config, dataset, config=config, **extra)
    )
    return experiments
