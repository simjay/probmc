"""UQ suite experiment builder.

Builds experiments for uncertainty quantification benchmarks.
UQ benchmarks run ProbMC (with estimate_variance=True) and probabilistic
baselines (PMF, BPMF) that can also produce variance estimates.
"""

from typing import Any, Dict, List, Tuple

import numpy as np

from probmc.benchmarks.suites.common import (
    build_baseline_experiments,
    build_probmc_experiment,
    get_probmc_configs,
)


def build_experiments(
    benchmark_config: Dict[str, Any],
    config: Dict[str, Any],
    dataset: Tuple[np.ndarray, np.ndarray],
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Build experiments for UQ suite.

    UQ experiments always use ``estimate_variance=True``.
    """
    baseline_methods = benchmark_config.get("baseline_methods", [])
    extra: Dict[str, Any] = {"estimate_variance": True}

    experiments: List[Dict[str, Any]] = []

    # Baseline experiments (PMF / BPMF for UQ)
    experiments.extend(
        build_baseline_experiments(baseline_methods, config, dataset, **extra)
    )

    # ProbMC experiments (one per variant)
    pcs = get_probmc_configs(benchmark_config, config)
    for pc in pcs:
        experiments.append(build_probmc_experiment(pc, dataset, **extra))

    return experiments
