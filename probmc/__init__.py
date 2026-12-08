"""
Probabilistic Matrix Completion Framework

A flexible Python framework for matrix completion that separates deterministic
structure from probabilistic variability and quantifies uncertainty in imputations.
"""

from importlib.metadata import version

__version__ = version("probmc")
__author__ = "Jaehyun Sim"

from probmc.core.model import ProbabilisticMatrixCompletion

__all__ = [
    "ProbabilisticMatrixCompletion",
]
