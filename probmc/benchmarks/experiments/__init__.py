"""
Experiment package for probabilistic matrix completion.

Provides AccuracyExperiment, UQExperiment, and ExperimentResult.
"""

from probmc.benchmarks.experiments.base import ExperimentResult
from probmc.benchmarks.experiments.accuracy import AccuracyExperiment
from probmc.benchmarks.experiments.uq import UQExperiment

__all__ = [
    "AccuracyExperiment",
    "ExperimentResult",
    "UQExperiment",
]
