"""
Calibration strategies for uncertainty quantification.

Provides a Calibrator abstraction that computes the quantile ``q`` used in
prediction intervals ``X_pred +/- q * std``.  Two concrete strategies:

- ``ConformalCalibrator`` -- data-driven quantile from held-out surprise
  scores (distribution-free coverage guarantee).
- ``GaussianCalibrator`` -- Gaussian z-score (parametric, no holdout needed).

Also exposes the pure helper functions ``compute_conformal_scores`` and
``weighted_quantile`` for use during the calibration fitting phase.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------


def compute_conformal_scores(
    X_true: np.ndarray,
    E_X: np.ndarray,
    E_X2: np.ndarray,
    mask: np.ndarray,
    W: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Compute conformal nonconformity scores on held-out entries.

    score_ij = |X_true_ij - E[X_ij]| / sqrt(max(E[X^2_ij] - (E[X_ij])^2, eps))

    A small numerical floor (1e-8) avoids division by zero while keeping
    all scores finite so that np.percentile always returns a finite q.

    Returns:
        Tuple of (scores, score_weights).  score_weights is None when
        W is not provided, otherwise W[mask == 1] aligned with scores.
    """
    observed = mask == 1
    errors = np.abs(X_true[observed] - E_X[observed])
    raw_var = np.maximum(E_X2[observed] - E_X[observed] ** 2, 1e-8)
    std = np.sqrt(raw_var)
    scores = errors / std
    score_weights = W[observed] if W is not None else None
    return scores, score_weights


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    """
    Compute a weighted quantile (Tibshirani et al., 2019).

    Used for conformal prediction under covariate shift (MNAR): each
    conformal score is weighted by the IPS weight of its entry so
    that the calibration quantile reflects the unbiased test
    distribution rather than the biased calibration distribution.
    """
    sorted_idx = np.argsort(values)
    sorted_values = values[sorted_idx]
    sorted_weights = weights[sorted_idx]
    cumulative = np.cumsum(sorted_weights)
    cumulative = cumulative / cumulative[-1]
    idx = np.searchsorted(cumulative, quantile)
    idx = min(idx, len(sorted_values) - 1)
    return float(sorted_values[idx])


# ---------------------------------------------------------------------------
# Calibrator abstraction
# ---------------------------------------------------------------------------


class Calibrator(ABC):
    """Computes the quantile q for prediction intervals X_pred +/- q * std."""

    @abstractmethod
    def quantile(self, confidence_level: float) -> float:
        """Return the scaling factor q for the given confidence level."""

    @property
    @abstractmethod
    def method(self) -> str:
        """Short label for serialization and display (e.g. 'holdout', 'cv+', 'gaussian')."""

    @property
    def scores(self) -> Optional[np.ndarray]:
        """Conformal scores, if available. None for non-conformal calibrators."""
        return None

    @property
    def weights(self) -> Optional[np.ndarray]:
        """IPS weights aligned with scores, if available."""
        return None


class ConformalCalibrator(Calibrator):
    """
    Data-driven calibration from held-out conformal surprise scores.

    Stores the scores (and optional IPS weights) computed during the
    calibration phase.  ``quantile()`` returns the empirical percentile
    (or weighted percentile when IPS weights are present).
    """

    def __init__(
        self,
        conformal_scores: np.ndarray,
        conformal_weights: Optional[np.ndarray] = None,
        calibration_method: str = "holdout",
    ):
        self._scores = conformal_scores
        self._weights = conformal_weights
        self._method = calibration_method

    def quantile(self, confidence_level: float) -> float:
        if self._weights is not None:
            return weighted_quantile(self._scores, self._weights, confidence_level)
        return float(np.percentile(self._scores, 100 * confidence_level))

    @property
    def method(self) -> str:
        return self._method

    @property
    def scores(self) -> Optional[np.ndarray]:
        return self._scores

    @property
    def weights(self) -> Optional[np.ndarray]:
        return self._weights


class GaussianCalibrator(Calibrator):
    """
    Parametric calibration using the Gaussian z-score.

    Stateless -- ``quantile()`` returns ``norm.ppf((1 + alpha) / 2)``.
    No holdout data is needed, so all observations can be used for training.
    """

    def quantile(self, confidence_level: float) -> float:
        return float(norm.ppf((1 + confidence_level) / 2))

    @property
    def method(self) -> str:
        return "gaussian"
