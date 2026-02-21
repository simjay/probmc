"""
Benchmarks package for ProbMC.

Provides Benchmark, BenchmarkResult, AccuracyExperiment, and ExperimentResult.

Baselines are organised by category under ``baselines/``:
  - bias/          (global_mean, bias_only)
  - latent_factor/ (biased_mf, als, nmf)
  - neighborhood/  (item_knn, user_knn)
  - nuclear/       (softimpute)
  - neural/        (neumf)
  - probabilistic/ (pmf, bpmf)

Use the baseline registry (``baselines.registry``) to discover and
instantiate baselines by name.
"""

from probmc.benchmarks.benchmark import Benchmark, BenchmarkResult
from probmc.benchmarks.experiments import AccuracyExperiment, ExperimentResult

__all__ = [
    "Benchmark",
    "BenchmarkResult",
    "AccuracyExperiment",
    "ExperimentResult",
]
