"""
Dataset loaders for ProbMC experiments and benchmarks.
"""

from probmc.benchmarks.datasets.coat import load_coat, load_coat_combined
from probmc.benchmarks.datasets.movielens import load_movielens
from probmc.benchmarks.datasets.synthetic import (
    apply_missingness_pattern,
    generate_synthetic_data,
    generate_synthetic_matrix,
)
from probmc.benchmarks.datasets.yahoo_r3 import load_yahoo_r3, load_yahoo_r3_train_test

__all__ = [
    "load_movielens",
    "load_coat",
    "load_coat_combined",
    "load_yahoo_r3",
    "load_yahoo_r3_train_test",
    "generate_synthetic_data",
    "apply_missingness_pattern",
    "generate_synthetic_matrix",
]
