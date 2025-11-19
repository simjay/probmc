"""
Dataset generation for ProbMC experiments and benchmarks.
"""

from probmc.datasets.missingness import (
    create_mcar_mask,
    create_mar_mask,
    create_mnar_mask,
    apply_mask,
    get_observed_indices,
    validate_mask,
)
from probmc.datasets.synthetic import generate_synthetic_data
from probmc.datasets.movielens import load_movielens
from probmc.datasets.netflix import load_netflix, load_netflix_sample

__all__ = [
    "create_mcar_mask",
    "create_mar_mask",
    "create_mnar_mask",
    "apply_mask",
    "get_observed_indices",
    "validate_mask",
    "generate_synthetic_data",
    "load_movielens",
    "load_netflix",
    "load_netflix_sample",
]
