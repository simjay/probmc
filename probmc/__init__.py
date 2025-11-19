"""
Probabilistic Matrix Completion Framework

A flexible Python framework for matrix completion that separates deterministic
structure from probabilistic variability and quantifies uncertainty in imputations.
"""

__version__ = "0.1.0"
__author__ = "Jaehyun Sim"

from probmc.core.model import ProbabilisticMatrixCompletion

__all__ = [
    "ProbabilisticMatrixCompletion",
]
