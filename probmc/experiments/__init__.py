"""
Experiment package for probabilistic matrix completion.

This package provides the core experiment wrappers used throughout
the thesis benchmarks.
"""

from probmc.experiments.experiment import (
    Experiment,
    ExperimentResult,
    BaselineExperiment,
)

__all__ = [
    "Experiment",
    "ExperimentResult",
    "BaselineExperiment",
]
