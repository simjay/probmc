"""
Core components for ProbMC.
"""

from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.core.residual import (
    IterativeSVDResidualLearner,
    ResidualLearner,
    SGDResidualLearner,
)
from probmc.core.structure import (
    ALSStructureLearner,
    IPSLinearStructureLearner,
    LinearStructureLearner,
    StructureLearner,
)
from probmc.core.utils import (
    denormalize_matrix,
    normalize_matrix,
    validate_inputs,
)
from probmc.core.propensity import estimate_propensities
from probmc.core.split import split_k_folds, split_train_test
from probmc.core.metrics import (
    bootstrap_ci,
    compute_all_metrics,
    compute_calibration,
    compute_calibration_error,
    compute_coverage,
    compute_mae,
    compute_mape,
    compute_rank_correlation,
    compute_rmse,
    compute_selective_risk,
    compute_wmape,
)

__all__ = [
    "ProbabilisticMatrixCompletion",
    "ResidualLearner",
    "IterativeSVDResidualLearner",
    "SGDResidualLearner",
    "StructureLearner",
    "LinearStructureLearner",
    "ALSStructureLearner",
    "IPSLinearStructureLearner",
    "validate_inputs",
    "normalize_matrix",
    "denormalize_matrix",
    "estimate_propensities",
    "split_k_folds",
    "split_train_test",
    "bootstrap_ci",
    "compute_all_metrics",
    "compute_rmse",
    "compute_mae",
    "compute_mape",
    "compute_wmape",
    "compute_rank_correlation",
    "compute_calibration",
    "compute_calibration_error",
    "compute_coverage",
    "compute_selective_risk",
]
