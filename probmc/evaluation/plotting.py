"""
Visualization tools for matrix completion results.
"""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from probmc.core.utils import get_observed_indices


def plot_predictions(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    M: Optional[np.ndarray] = None,
    title: str = "Predictions vs True Values",
    figsize: Tuple[int, int] = (10, 8),
) -> plt.Figure:
    """
    Plot predictions against true values.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        M: Binary mask (optional)
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    if M is None:
        M = np.ones_like(X_true)

    # Get observed indices
    row_idx, col_idx = get_observed_indices(M)
    true_values = X_true[row_idx, col_idx]
    pred_values = X_pred[row_idx, col_idx]

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=16)

    # Scatter plot
    axes[0, 0].scatter(true_values, pred_values, alpha=0.6, s=20)
    axes[0, 0].plot(
        [true_values.min(), true_values.max()],
        [true_values.min(), true_values.max()],
        "r--",
        lw=2,
    )
    axes[0, 0].set_xlabel("True Values")
    axes[0, 0].set_ylabel("Predictions")
    axes[0, 0].set_title("Predictions vs True Values")
    axes[0, 0].grid(True, alpha=0.3)

    # Residuals plot
    residuals = true_values - pred_values
    axes[0, 1].scatter(pred_values, residuals, alpha=0.6, s=20)
    axes[0, 1].axhline(y=0, color="r", linestyle="--", lw=2)
    axes[0, 1].set_xlabel("Predictions")
    axes[0, 1].set_ylabel("Residuals")
    axes[0, 1].set_title("Residuals vs Predictions")
    axes[0, 1].grid(True, alpha=0.3)

    # Histogram of residuals
    axes[1, 0].hist(residuals, bins=30, alpha=0.7, edgecolor="black")
    axes[1, 0].set_xlabel("Residuals")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("Residuals Distribution")
    axes[1, 0].grid(True, alpha=0.3)

    # Q-Q plot
    from scipy.stats import probplot

    probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q Plot of Residuals")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_uncertainty(
    X_pred: np.ndarray,
    X_var: np.ndarray,
    X_true: Optional[np.ndarray] = None,
    M: Optional[np.ndarray] = None,
    title: str = "Uncertainty Visualization",
    figsize: Tuple[int, int] = (12, 8),
) -> plt.Figure:
    """
    Plot uncertainty estimates.

    Args:
        X_pred: Predicted matrix
        X_var: Variance matrix
        X_true: True matrix (optional)
        M: Binary mask (optional)
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(title, fontsize=16)

    # Variance heatmap
    im1 = axes[0, 0].imshow(X_var, cmap="viridis", aspect="auto")
    axes[0, 0].set_title("Variance Heatmap")
    axes[0, 0].set_xlabel("Columns")
    axes[0, 0].set_ylabel("Rows")
    plt.colorbar(im1, ax=axes[0, 0])

    # Standard deviation heatmap
    std_dev = np.sqrt(X_var)
    im2 = axes[0, 1].imshow(std_dev, cmap="plasma", aspect="auto")
    axes[0, 1].set_title("Standard Deviation Heatmap")
    axes[0, 1].set_xlabel("Columns")
    axes[0, 1].set_ylabel("Rows")
    plt.colorbar(im2, ax=axes[0, 1])

    # Predictions heatmap
    im3 = axes[0, 2].imshow(X_pred, cmap="RdBu_r", aspect="auto")
    axes[0, 2].set_title("Predictions Heatmap")
    axes[0, 2].set_xlabel("Columns")
    axes[0, 2].set_ylabel("Rows")
    plt.colorbar(im3, ax=axes[0, 2])

    # Variance distribution
    axes[1, 0].hist(X_var.flatten(), bins=50, alpha=0.7, edgecolor="black")
    axes[1, 0].set_xlabel("Variance")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("Variance Distribution")
    axes[1, 0].set_yscale("log")
    axes[1, 0].grid(True, alpha=0.3)

    # Uncertainty vs prediction magnitude
    if M is not None:
        observed_mask = M == 1
        pred_obs = X_pred[observed_mask]
        var_obs = X_var[observed_mask]
    else:
        pred_obs = X_pred.flatten()
        var_obs = X_var.flatten()

    axes[1, 1].scatter(np.abs(pred_obs), var_obs, alpha=0.6, s=10)
    axes[1, 1].set_xlabel("|Prediction|")
    axes[1, 1].set_ylabel("Variance")
    axes[1, 1].set_title("Uncertainty vs Prediction Magnitude")
    axes[1, 1].grid(True, alpha=0.3)

    # Confidence intervals (if true values available)
    if X_true is not None and M is not None:
        from scipy.stats import norm

        z_score = norm.ppf(0.975)  # 95% CI

        observed_mask = M == 1
        true_obs = X_true[observed_mask]
        pred_obs = X_pred[observed_mask]
        std_obs = np.sqrt(X_var[observed_mask])

        lower_bound = pred_obs - z_score * std_obs
        upper_bound = pred_obs + z_score * std_obs

        covered = (true_obs >= lower_bound) & (true_obs <= upper_bound)
        coverage_rate = np.mean(covered)

        axes[1, 2].scatter(
            pred_obs[covered],
            true_obs[covered],
            alpha=0.6,
            s=20,
            label=f"Covered ({coverage_rate:.2%})",
        )
        axes[1, 2].scatter(
            pred_obs[~covered],
            true_obs[~covered],
            alpha=0.6,
            s=20,
            label=f"Not Covered ({1-coverage_rate:.2%})",
        )
        axes[1, 2].plot(
            [pred_obs.min(), pred_obs.max()],
            [pred_obs.min(), pred_obs.max()],
            "r--",
            lw=2,
        )
        axes[1, 2].set_xlabel("Predictions")
        axes[1, 2].set_ylabel("True Values")
        axes[1, 2].set_title("95% Confidence Interval Coverage")
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    else:
        axes[1, 2].text(
            0.5,
            0.5,
            "True values not provided\nfor coverage analysis",
            ha="center",
            va="center",
            transform=axes[1, 2].transAxes,
        )
        axes[1, 2].set_title("Coverage Analysis")

    plt.tight_layout()
    return fig


def plot_calibration(
    confidence_levels: np.ndarray,
    empirical_coverage: np.ndarray,
    title: str = "Calibration Plot",
    figsize: Tuple[int, int] = (8, 6),
) -> plt.Figure:
    """
    Plot calibration curve.

    Args:
        confidence_levels: Expected confidence levels
        empirical_coverage: Empirical coverage rates
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "r--", lw=2, label="Perfect Calibration")

    # Empirical calibration
    ax.plot(
        confidence_levels,
        empirical_coverage,
        "bo-",
        lw=2,
        markersize=8,
        label="Empirical Coverage",
    )

    # Fill area between perfect and empirical
    ax.fill_between(
        confidence_levels,
        confidence_levels,
        empirical_coverage,
        alpha=0.3,
        color="red",
        label="Calibration Error",
    )

    ax.set_xlabel("Expected Confidence Level")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Add diagonal grid
    ax.set_aspect("equal")

    plt.tight_layout()
    return fig


def plot_heatmap(
    X: np.ndarray,
    title: str = "Matrix Heatmap",
    cmap: str = "RdBu_r",
    figsize: Tuple[int, int] = (8, 6),
    mask: Optional[np.ndarray] = None,
) -> plt.Figure:
    """
    Plot matrix as heatmap.

    Args:
        X: Matrix to plot
        title: Plot title
        cmap: Colormap
        figsize: Figure size
        mask: Binary mask for missing values

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    if mask is not None:
        # Create masked array for missing values
        X_masked = np.ma.masked_where(mask == 0, X)
        im = ax.imshow(X_masked, cmap=cmap, aspect="auto")
    else:
        im = ax.imshow(X, cmap=cmap, aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")

    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    return fig


def plot_comparison(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    X_var: np.ndarray,
    M: Optional[np.ndarray] = None,
    title: str = "Matrix Completion Results",
    figsize: Tuple[int, int] = (15, 10),
) -> plt.Figure:
    """
    Comprehensive comparison plot.

    Args:
        X_true: True matrix
        X_pred: Predicted matrix
        X_var: Variance matrix
        M: Binary mask
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(title, fontsize=16)

    # True matrix
    im1 = axes[0, 0].imshow(X_true, cmap="RdBu_r", aspect="auto")
    axes[0, 0].set_title("True Matrix")
    axes[0, 0].set_xlabel("Columns")
    axes[0, 0].set_ylabel("Rows")
    plt.colorbar(im1, ax=axes[0, 0])

    # Predicted matrix
    im2 = axes[0, 1].imshow(X_pred, cmap="RdBu_r", aspect="auto")
    axes[0, 1].set_title("Predicted Matrix")
    axes[0, 1].set_xlabel("Columns")
    axes[0, 1].set_ylabel("Rows")
    plt.colorbar(im2, ax=axes[0, 1])

    # Absolute error
    abs_error = np.abs(X_true - X_pred)
    im3 = axes[0, 2].imshow(abs_error, cmap="viridis", aspect="auto")
    axes[0, 2].set_title("Absolute Error")
    axes[0, 2].set_xlabel("Columns")
    axes[0, 2].set_ylabel("Rows")
    plt.colorbar(im3, ax=axes[0, 2])

    # Variance
    im4 = axes[1, 0].imshow(X_var, cmap="plasma", aspect="auto")
    axes[1, 0].set_title("Variance")
    axes[1, 0].set_xlabel("Columns")
    axes[1, 0].set_ylabel("Rows")
    plt.colorbar(im4, ax=axes[1, 0])

    # Scatter plot
    if M is not None:
        observed_mask = M == 1
        true_obs = X_true[observed_mask]
        pred_obs = X_pred[observed_mask]
    else:
        true_obs = X_true.flatten()
        pred_obs = X_pred.flatten()

    axes[1, 1].scatter(true_obs, pred_obs, alpha=0.6, s=20)
    axes[1, 1].plot(
        [true_obs.min(), true_obs.max()], [true_obs.min(), true_obs.max()], "r--", lw=2
    )
    axes[1, 1].set_xlabel("True Values")
    axes[1, 1].set_ylabel("Predictions")
    axes[1, 1].set_title("Predictions vs True Values")
    axes[1, 1].grid(True, alpha=0.3)

    # Residuals histogram
    residuals = true_obs - pred_obs
    axes[1, 2].hist(residuals, bins=30, alpha=0.7, edgecolor="black")
    axes[1, 2].set_xlabel("Residuals")
    axes[1, 2].set_ylabel("Frequency")
    axes[1, 2].set_title("Residuals Distribution")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    title: str = "Metrics Comparison",
    figsize: Tuple[int, int] = (12, 8),
) -> plt.Figure:
    """
    Plot comparison of metrics across different methods.

    Args:
        metrics_dict: Dictionary of {method_name: {metric_name: value}}
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    methods = list(metrics_dict.keys())

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=16)

    # RMSE comparison
    rmse_values = [metrics_dict[method].get("rmse", np.nan) for method in methods]
    axes[0, 0].bar(methods, rmse_values)
    axes[0, 0].set_title("RMSE Comparison")
    axes[0, 0].set_ylabel("RMSE")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # MAE comparison
    mae_values = [metrics_dict[method].get("mae", np.nan) for method in methods]
    axes[0, 1].bar(methods, mae_values)
    axes[0, 1].set_title("MAE Comparison")
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].tick_params(axis="x", rotation=45)

    # NLL comparison (if available)
    nll_values = [metrics_dict[method].get("nll", np.nan) for method in methods]
    if not all(np.isnan(nll_values)):
        axes[1, 0].bar(methods, nll_values)
        axes[1, 0].set_title("NLL Comparison")
        axes[1, 0].set_ylabel("NLL")
        axes[1, 0].tick_params(axis="x", rotation=45)
    else:
        axes[1, 0].text(
            0.5,
            0.5,
            "NLL not available",
            ha="center",
            va="center",
            transform=axes[1, 0].transAxes,
        )
        axes[1, 0].set_title("NLL Comparison")

    # Coverage comparison (if available)
    coverage_values = [
        metrics_dict[method].get("coverage_95", np.nan) for method in methods
    ]
    if not all(np.isnan(coverage_values)):
        axes[1, 1].bar(methods, coverage_values)
        axes[1, 1].set_title("95% Coverage Comparison")
        axes[1, 1].set_ylabel("Coverage Rate")
        axes[1, 1].tick_params(axis="x", rotation=45)
        axes[1, 1].axhline(y=0.95, color="r", linestyle="--", label="Target Coverage")
        axes[1, 1].legend()
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "Coverage not available",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        axes[1, 1].set_title("Coverage Comparison")

    plt.tight_layout()
    return fig
