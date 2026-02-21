"""
Experiment package for probabilistic matrix completion.

Provides Experiment (alias for AccuracyExperiment), UQExperiment, and ExperimentResult.
probmc.benchmarks imports Experiment for benchmark execution.
"""

from probmc.experiments.base import BaseExperiment, ExperimentResult
from probmc.experiments.accuracy import AccuracyExperiment
from probmc.experiments.uq import UQExperiment

Experiment = AccuracyExperiment  # backward compatibility

__all__ = [
    "AccuracyExperiment",
    "BaseExperiment",
    "Experiment",
    "ExperimentResult",
    "UQExperiment",
]
