"""Calibration suite — PMC-only, Gaussian vs holdout vs CV+."""

from typing import Any, Dict, List, Tuple

import numpy as np

from probmc.benchmarks.suites.common import get_probmc_configs
from probmc.core import split_train_test


def build_experiments(
    benchmark_config: Dict[str, Any],
    config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Build calibration experiments (PMC only)."""
    from probmc.benchmarks.benchmark import Benchmark

    missingness_type = benchmark_config.get("missingness_type")
    dataset_config = benchmark_config.get("dataset", {})
    dataset_type = dataset_config.get("type")

    use_mnar_natural = (
        missingness_type == "mnar"
        and dataset_type in ("coat", "yahoo_r3")
    )

    extra = {"missingness_type": missingness_type, "category": "calibration"}

    if use_mnar_natural:
        X_train, M_train, X_test, M_test = Benchmark.load_dataset_train_test(
            dataset_config
        )
        X = X_train.copy()
        rows, cols = np.where(M_test == 1)
        for r, c in zip(rows, cols):
            X[r, c] = X_test[r, c]
        test_mask = M_test
        ds = (X, M_train)
        extra["test_mask"] = test_mask
    else:
        ds = dataset

    probmc_configs = get_probmc_configs(benchmark_config, config)

    experiments = []
    for pc in probmc_configs:
        exp = {
            **pc,
            "dataset": ds,
            "_calibration": True,
            **extra,
        }
        experiments.append(exp)

    return experiments
