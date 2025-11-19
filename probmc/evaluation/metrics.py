"""
Evaluation metrics for matrix completion.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.stats import norm


def compute_all_metrics(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: Optional[np.ndarray] = None,
    M: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute all evaluation metrics.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        X_var: Predicted variance (optional)
        M: Binary mask (optional)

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
        metrics["nll"] = compute_nll(X_true, X_pred, X_var, M)
        metrics["coverage_95"] = compute_coverage(X_true, X_pred, X_var, 0.95, M)
        metrics["coverage_90"] = compute_coverage(X_true, X_pred, X_var, 0.90, M)

        # Compute calibration
        conf_levels, emp_coverage = compute_calibration(X_true, X_pred, X_var, M)
        metrics["calibration"] = {
            "confidence_levels": conf_levels,
            "empirical_coverage": emp_coverage,
        }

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

    from scipy.stats import spearmanr

    true_values = X_true[observed_mask]
    pred_values = X_pred[observed_mask]

    correlation, _ = spearmanr(true_values, pred_values)
    # Ensure always return a float
    if isinstance(correlation, np.ndarray):
        correlation = correlation.item()
    return float(correlation) if not np.isnan(correlation) else 0.0


def compute_confidence_intervals(
    X_pred: np.ndarray,
    X_var: np.ndarray,
    confidence_level: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute confidence intervals for predictions.

    Args:
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    # Compute z-score for confidence level
    z_score = norm.ppf((1 + confidence_level) / 2)

    # Compute standard deviations
    std_devs = np.sqrt(np.maximum(X_var, 1e-8))

    # Compute confidence intervals
    lower_bound = X_pred - z_score * std_devs
    upper_bound = X_pred + z_score * std_devs

    return lower_bound, upper_bound


def compute_nll(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    M: Optional[np.ndarray] = None,
) -> float:
    """
    Compute Negative Log-Likelihood.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        M: Binary mask (if None, use all entries)

    Returns:
        NLL value
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.inf

    # Compute log-likelihood for normal distribution
    residuals = X_true[observed_mask] - X_pred[observed_mask]
    variances = X_var[observed_mask]

    # Avoid division by zero
    variances = np.maximum(variances, 1e-8)

    # NLL = -log(p(x)) = 0.5 * log(2πσ²) + (x-μ)²/(2σ²)
    nll = 0.5 * (np.log(2 * np.pi * variances) + residuals**2 / variances)

    return np.mean(nll)


def compute_calibration(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    M: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration metrics.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        M: Binary mask (if None, use all entries)
        n_bins: Number of bins for calibration

    Returns:
        Tuple of (confidence_levels, empirical_coverage)
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return np.array([]), np.array([])

    residuals = X_true[observed_mask] - X_pred[observed_mask]
    std_devs = np.sqrt(np.maximum(X_var[observed_mask], 1e-8))

    # Normalize residuals
    normalized_residuals = residuals / std_devs

    # Compute confidence levels
    confidence_levels = np.linspace(0, 1, n_bins + 1)[1:]

    # Compute empirical coverage
    empirical_coverage = []
    for conf_level in confidence_levels:
        # Find z-score for confidence level
        z_score = norm.ppf((1 + conf_level) / 2)

        # Compute empirical coverage
        coverage = np.mean(np.abs(normalized_residuals) <= z_score)
        empirical_coverage.append(coverage)

    return np.array(confidence_levels), np.array(empirical_coverage)


def compute_coverage(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    confidence_level: float = 0.95,
    M: Optional[np.ndarray] = None,
) -> float:
    """
    Compute coverage of confidence intervals.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix (mean)
        X_var: Predicted variance
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        M: Binary mask (if None, use all entries)

    Returns:
        Coverage rate
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return 0.0

    # Compute z-score for confidence level
    z_score = norm.ppf((1 + confidence_level) / 2)

    # Compute confidence intervals
    std_devs = np.sqrt(np.maximum(X_var[observed_mask], 1e-8))
    lower_bound = X_pred[observed_mask] - z_score * std_devs
    upper_bound = X_pred[observed_mask] + z_score * std_devs

    # Check coverage
    true_values = X_true[observed_mask]
    covered = (true_values >= lower_bound) & (true_values <= upper_bound)
    coverage_rate = np.mean(covered)

    return float(coverage_rate)


def compute_auc(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    M: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> float:
    """
    Compute Area Under the Curve for binary classification.

    Args:
        X_true: True binary matrix
        X_pred: Predicted probabilities
        M: Binary mask (if None, use all entries)
        threshold: Threshold for binary classification

    Returns:
        AUC value
    """
    if M is None:
        M = np.ones_like(X_true)

    # Only compute on observed entries
    observed_mask = M == 1
    if not np.any(observed_mask):
        return 0.5

    from sklearn.metrics import roc_auc_score  # type: ignore

    true_values = X_true[observed_mask]
    pred_values = X_pred[observed_mask]

    # Convert to binary if needed
    if np.unique(true_values).size > 2:
        true_binary = (true_values > threshold).astype(int)
    else:
        true_binary = true_values

    try:
        auc = roc_auc_score(true_binary, pred_values)
        return float(auc)
    except ValueError:
        return 0.5
