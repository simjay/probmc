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
    LinearStructureLearner,
    StructureLearner,
)
from probmc.core.utils import (
    denormalize_matrix,
    normalize_matrix,
    validate_inputs,
)
from probmc.core.propensity import (
    compute_snips_weights,
    estimate_propensities,
)
from probmc.core.split import split_k_folds, split_train_test
from probmc.core.uncertainty import (
    Calibrator,
    ConformalCalibrator,
    GaussianCalibrator,
    compute_conformal_scores,
    weighted_quantile,
)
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
    "validate_inputs",
    "normalize_matrix",
    "denormalize_matrix",
    "estimate_propensities",
    "compute_snips_weights",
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
    "Calibrator",
    "ConformalCalibrator",
    "GaussianCalibrator",
    "compute_conformal_scores",
    "weighted_quantile",
]
