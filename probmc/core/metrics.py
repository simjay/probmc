"""
Core metrics for matrix completion evaluation.

All metrics for evaluating matrix completion models, including basic metrics
(RMSE, MAE) and uncertainty quantification metrics (calibration, coverage).
"""

from typing import Any, Dict, Iterable, Optional, Tuple

import warnings

import numpy as np
from scipy.stats import norm, spearmanr

# Try to import ConstantInputWarning for scipy >= 1.9
try:
    from scipy.stats._warnings_errors import ConstantInputWarning
except ImportError:
    # Fallback for older scipy versions
    ConstantInputWarning = RuntimeWarning


def compute_all_metrics(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: Optional[np.ndarray] = None,
    M: Optional[np.ndarray] = None,
    conformal_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute all evaluation metrics.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        X_var: Predicted variance (optional)
        M: Binary mask (optional)
        conformal_scores: Conformal calibration scores (optional). When
            provided, coverage and calibration metrics use conformal
            quantiles instead of Gaussian z-scores.

    Returns:
        Dictionary of metrics
    """
    metrics: Dict[str, Any] = {
        "rmse": compute_rmse(X_true, X_pred, M),
        "mae": compute_mae(X_true, X_pred, M),
        "mape": compute_mape(X_true, X_pred, M),
        "wmape": compute_wmape(X_true, X_pred, M),
        "rank_correlation": compute_rank_correlation(X_true, X_pred, M),
    }

    if X_var is not None:
        metrics["coverage_95"] = compute_coverage(
            X_true, X_pred, X_var, 0.95, M, conformal_scores=conformal_scores
        )
        metrics["coverage_90"] = compute_coverage(
            X_true, X_pred, X_var, 0.90, M, conformal_scores=conformal_scores
        )

        conf_levels, emp_coverage = compute_calibration(
            X_true, X_pred, X_var, M, conformal_scores=conformal_scores
        )
        metrics["calibration"] = {
            "confidence_levels": conf_levels,
            "empirical_coverage": emp_coverage,
        }
        metrics["calibration_error"] = compute_calibration_error(
            X_true, X_pred, X_var, M, n_bins=10, conformal_scores=conformal_scores
        )

        sel = compute_selective_risk(X_true, X_pred, X_var, M)
        metrics["selective_risk"] = sel
        for f, rmse in sel.items():
            metrics[f"selective_rmse_{int(f * 100)}"] = rmse

    return metrics


def compute_rmse(
    X_true: np.ndarray, X_pred: np.ndarray, M: Optional[np.ndarray] = None
) -> float:
    """
    Compute Root Mean Square Error.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        M: Binary mask (if None, use all entries). For proper evaluation,
            M should be a test mask (not training mask) to assess generalization.

    Returns:
        RMSE value
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.inf

    squared_errors = (X_true[observed_mask] - X_pred[observed_mask]) ** 2
    rmse = np.sqrt(np.mean(squared_errors))

    return rmse


def compute_mae(
    X_true: np.ndarray, X_pred: np.ndarray, M: Optional[np.ndarray] = None
) -> float:
    """
    Compute Mean Absolute Error.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        M: Binary mask (if None, use all entries). For proper evaluation,
            M should be a test mask (not training mask) to assess generalization.

    Returns:
        MAE value
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.inf

    abs_errors = np.abs(X_true[observed_mask] - X_pred[observed_mask])
    mae = np.mean(abs_errors)

    return mae


def compute_mape(
    X_true: np.ndarray, X_pred: np.ndarray, M: Optional[np.ndarray] = None
) -> float:
    """
    Compute Mean Absolute Percentage Error.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        M: Binary mask (if None, use all entries). For proper evaluation,
            M should be a test mask (not training mask) to assess generalization.

    Returns:
        MAPE value
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.inf

    true_values = X_true[observed_mask]
    pred_values = X_pred[observed_mask]

    # Avoid division by zero
    non_zero_mask = np.abs(true_values) > 1e-8
    if not np.any(non_zero_mask):
        return np.inf

    true_values = true_values[non_zero_mask]
    pred_values = pred_values[non_zero_mask]

    percentage_errors = np.abs((true_values - pred_values) / true_values)
    mape = np.mean(percentage_errors) * 100  # Convert to percentage

    return mape


def compute_wmape(
    X_true: np.ndarray, X_pred: np.ndarray, M: Optional[np.ndarray] = None
) -> float:
    """
    Compute Weighted Mean Absolute Percentage Error.

    WMAPE = sum(abs(error)) / sum(abs(actual)) * 100

    Unlike MAPE, WMAPE:
    - Is symmetric (treats over/under-predictions equally)
    - Is more robust to zeros in true values
    - Weights errors by magnitude of true values
    - Better for data with varied scales

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        M: Binary mask (if None, use all entries). For proper evaluation,
            M should be a test mask (not training mask) to assess generalization.

    Returns:
        WMAPE value (as percentage)
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.inf

    true_values = X_true[observed_mask]
    pred_values = X_pred[observed_mask]

    # Compute WMAPE
    total_absolute_error = np.sum(np.abs(true_values - pred_values))
    total_absolute_true = np.sum(np.abs(true_values))

    # Avoid division by zero
    if total_absolute_true < 1e-8:
        return np.inf

    wmape = (total_absolute_error / total_absolute_true) * 100

    return wmape


def compute_rank_correlation(
    X_true: np.ndarray, X_pred: np.ndarray, M: Optional[np.ndarray] = None
) -> float:
    """
    Compute Spearman rank correlation.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        M: Binary mask (if None, use all entries)

    Returns:
        Rank correlation coefficient
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return 0.0

    true_values = X_true[observed_mask]
    pred_values = X_pred[observed_mask]

    # Check if either array is constant (correlation undefined)
    # Use small tolerance for floating point comparison
    if np.std(true_values) < 1e-10 or np.std(pred_values) < 1e-10:
        return 0.0

    # Suppress ConstantInputWarning from scipy.stats
    # The warning occurs when input arrays are constant
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConstantInputWarning)
        correlation, _ = spearmanr(true_values, pred_values)
    
    # Ensure always return a float
    if isinstance(correlation, np.ndarray):
        correlation = correlation.item()
    return float(correlation) if not np.isnan(correlation) else 0.0


def compute_selective_risk(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    M: Optional[np.ndarray] = None,
    fractions: Iterable[float] = (0.1, 0.3, 0.5, 0.7, 1.0),
) -> Dict[float, float]:
    """
    Compute selective RMSE at increasing fractions of most-confident entries.

    Sort evaluation entries by predicted uncertainty (ascending). For each
    fraction f, take the most confident f fraction of entries and compute
    RMSE on those only. Used for selective risk / coverage curves (BM_PLAN §6.2.4).

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        M: Binary mask (1 = evaluate on these entries). If None, use all.
        fractions: Fractions of most-confident entries (default 0.1–1.0).

    Returns:
        Dict mapping fraction -> RMSE on that subset (e.g. {0.3: 0.82}).
    """
    if M is None:
        M = np.ones_like(X_true)
    observed = (M == 1).flatten()
    if not np.any(observed):
        return {f: np.inf for f in fractions}
    y = X_true.flatten()[observed]
    yhat = X_pred.flatten()[observed]
    v = np.maximum(X_var.flatten()[observed], 1e-12)
    order = np.argsort(v)
    y = y[order]
    yhat = yhat[order]
    n = len(y)
    out: Dict[float, float] = {}
    for f in fractions:
        k = max(1, int(np.round(f * n)))
        ek = (y[:k] - yhat[:k]) ** 2
        out[f] = float(np.sqrt(np.mean(ek)))
    return out


def compute_calibration(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    M: Optional[np.ndarray] = None,
    n_bins: int = 10,
    conformal_scores: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration metrics.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        M: Binary mask (if None, use all entries)
        n_bins: Number of bins for calibration
        conformal_scores: If provided, use conformal quantiles instead of
            Gaussian z-scores to define confidence intervals.

    Returns:
        Tuple of (confidence_levels, empirical_coverage)
    """
    if M is None:
        M = np.ones_like(X_true)

    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.array([]), np.array([])

    residuals = X_true[observed_mask] - X_pred[observed_mask]
    std_devs = np.sqrt(np.maximum(X_var[observed_mask], 1e-8))
    normalized_residuals = np.abs(residuals / std_devs)

    confidence_levels = np.linspace(0, 1, n_bins + 1)[1:]

    empirical_coverage = []
    for conf_level in confidence_levels:
        if conformal_scores is not None:
            threshold = float(np.percentile(conformal_scores, 100 * conf_level))
        else:
            threshold = norm.ppf((1 + conf_level) / 2)
        coverage = np.mean(normalized_residuals <= threshold)
        empirical_coverage.append(coverage)

    return np.array(confidence_levels), np.array(empirical_coverage)


def compute_calibration_error(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    M: Optional[np.ndarray] = None,
    n_bins: int = 10,
    conformal_scores: Optional[np.ndarray] = None,
) -> float:
    """
    Compute calibration error as mean absolute deviation from ideal calibration.

    Uses compute_calibration(confidence_levels, empirical_coverage). Summary
    = mean(|confidence_levels - empirical_coverage|). Lower is better; 0 = perfectly
    calibrated.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        M: Binary mask (1 = evaluate on these entries). If None, use all.
        n_bins: Number of bins for calibration.
        conformal_scores: If provided, use conformal quantiles instead of
            Gaussian z-scores.

    Returns:
        Calibration error (scalar).
    """
    conf_levels, emp_coverage = compute_calibration(
        X_true, X_pred, X_var, M, n_bins=n_bins, conformal_scores=conformal_scores
    )
    if conf_levels.size == 0:
        return np.inf
    return float(np.mean(np.abs(conf_levels - emp_coverage)))


def bootstrap_ci(
    values: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    random_state: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval for the mean of values.

    Resample rows with replacement n_bootstrap times; compute mean each time;
    take alpha/2 and 1 - alpha/2 percentiles (BM_PLAN §9.1).

    Args:
        values: 1D array of metric values (e.g. per-run RMSE).
        alpha: Significance level (default 0.05 → 95% CI).
        n_bootstrap: Number of bootstrap samples.
        random_state: Random seed for reproducibility.

    Returns:
        (lower, upper) bounds of the CI.
    """
    values = np.asarray(values).flatten()
    n = values.size
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(random_state)
    boot_means = [
        float(np.mean(rng.choice(values, size=n, replace=True)))
        for _ in range(n_bootstrap)
    ]
    boot = np.array(boot_means)
    lower = float(np.percentile(boot, 100 * alpha / 2))
    upper = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return (lower, upper)


def compute_coverage(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    confidence_level: float = 0.95,
    M: Optional[np.ndarray] = None,
    conformal_scores: Optional[np.ndarray] = None,
) -> float:
    """
    Compute coverage of confidence intervals.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        M: Binary mask (if None, use all entries)
        conformal_scores: If provided, use np.percentile(conformal_scores,
            100*confidence_level) as the interval half-width multiplier
            instead of the Gaussian z-score.

    Returns:
        Coverage rate
    """
    if M is None:
        M = np.ones_like(X_true)

    observed_mask = M == 1
    if not np.any(observed_mask):
        return 0.0

    if conformal_scores is not None:
        q = float(np.percentile(conformal_scores, 100 * confidence_level))
    else:
        q = norm.ppf((1 + confidence_level) / 2)

    std_devs = np.sqrt(np.maximum(X_var[observed_mask], 1e-8))
    lower_bound = X_pred[observed_mask] - q * std_devs
    upper_bound = X_pred[observed_mask] + q * std_devs

    true_values = X_true[observed_mask]
    covered = (true_values >= lower_bound) & (true_values <= upper_bound)
    coverage_rate = np.mean(covered)

    return float(coverage_rate)


