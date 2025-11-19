"""
Publication-quality figure generation from benchmark results.

Generates vector (PDF) and raster (PNG) figures with publication styling.
"""

from pathlib import Path
from typing import Dict, List, Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from probmc.benchmarks.benchmark import BenchmarkResult


def set_publication_style():
    """Set matplotlib style for publication-quality figures."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["figure.titlesize"] = 12
    plt.rcParams["pdf.fonttype"] = 42  # TrueType fonts for PDF
    plt.rcParams["ps.fonttype"] = 42


def generate_comparison_plot(
    benchmark_result: BenchmarkResult,
    metric: str = "rmse",
    style: Literal["bar", "box"] = "bar",
    save_path: Optional[str] = None,
    figsize: tuple = (8, 5),
    dpi: int = 300,
) -> None:
    """
    Generate method comparison plot.

    Args:
        benchmark_result: BenchmarkResult from benchmark
        metric: Metric to plot ('rmse', 'mae', etc.)
        style: Plot style ('bar' or 'box')
        save_path: Path to save figure (saves both PDF and PNG)
        figsize: Figure size in inches
        dpi: Resolution for raster output

    Example:
        from probmc.paper import generate_comparison_plot

        generate_comparison_plot(
            benchmark_result,
            metric='rmse',
            style='bar',
            save_path='figures/method_comparison.pdf'
        )
    """
    set_publication_style()

    df = benchmark_result.comparison
    metric_mean = f"{metric}_mean"
    metric_std = f"{metric}_std"

    if metric_mean not in df.columns:
        raise ValueError(f"Metric {metric} not in benchmark results")

    fig, ax = plt.subplots(figsize=figsize)

    if style == "bar":
        # Bar plot with error bars
        x_pos = np.arange(len(df))
        bars = ax.bar(
            x_pos,
            df[metric_mean],
            yerr=df[metric_std] if metric_std in df.columns else None,
            capsize=5,
            alpha=0.8,
            color="steelblue",
            edgecolor="black",
            linewidth=0.5,
        )

        # Highlight best method
        best_idx = df[metric_mean].idxmin()
        bars[best_idx].set_color("coral")
        bars[best_idx].set_edgecolor("darkred")
        bars[best_idx].set_linewidth(1.5)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(df["method"], rotation=45, ha="right")
        ax.set_ylabel(f"{metric.upper()}")
        ax.set_xlabel("Method")

    elif style == "box":
        # Box plot showing distribution
        # Need to extract individual results from benchmark
        methods = df["method"].tolist()
        data = []
        labels = []

        for method in methods:
            method_results = [
                r.metrics[metric]
                for r in benchmark_result.results
                if r.metadata["name"] == method
            ]
            if method_results:
                data.append(method_results)
                labels.append(method)

        bp = ax.boxplot(
            data,
            labels=labels,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "red", "markersize": 5},
        )

        # Color boxes
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.7)

        ax.set_ylabel(f"{metric.upper()}")
        ax.set_xlabel("Method")
        plt.xticks(rotation=45, ha="right")

    ax.set_title(f"{benchmark_result.name}: {metric.upper()} Comparison")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()

    # Save figure
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as PDF (vector)
        pdf_path = save_path.with_suffix(".pdf")
        plt.savefig(pdf_path, dpi=dpi, bbox_inches="tight")

        # Save as PNG (raster)
        png_path = save_path.with_suffix(".png")
        plt.savefig(png_path, dpi=dpi, bbox_inches="tight")

        print("Saved figures to:")
        print(f"  {pdf_path}")
        print(f"  {png_path}")
    else:
        plt.show()

    plt.close()


def generate_category_plot(
    benchmark_result: BenchmarkResult,
    metric: str = "rmse",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6),
    dpi: int = 300,
) -> None:
    """
    Generate plot grouped by category (rank-based, stochastic, neural, probmc).

    Args:
        benchmark_result: BenchmarkResult from benchmark
        metric: Metric to plot
        save_path: Path to save figure
        figsize: Figure size
        dpi: Resolution

    Example:
        generate_category_plot(
            benchmark_result,
            save_path='figures/category_comparison.pdf'
        )
    """
    set_publication_style()

    # Extract data with categories
    plot_data = []

    for result in benchmark_result.results:
        category = result.metadata.get("category", "other")
        method = result.metadata["name"]
        value = result.metrics.get(metric, np.nan)

        plot_data.append({"category": category, "method": method, metric: value})

    plot_df = pd.DataFrame(plot_data)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Define category colors
    category_colors = {
        "rank_based": "#1f77b4",
        "stochastic": "#ff7f0e",
        "neural": "#2ca02c",
        "probmc": "#d62728",
    }

    # Plot with categorical grouping
    sns.boxplot(data=plot_df, x="category", y=metric, palette=category_colors, ax=ax)

    # Add individual points
    sns.stripplot(
        data=plot_df, x="category", y=metric, color="black", alpha=0.3, size=3, ax=ax
    )

    ax.set_xlabel("Category")
    ax.set_ylabel(f"{metric.upper()}")
    ax.set_title(f"{benchmark_result.name}: {metric.upper()} by Category")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Save
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        pdf_path = save_path.with_suffix(".pdf")
        png_path = save_path.with_suffix(".png")

        plt.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
        plt.savefig(png_path, dpi=dpi, bbox_inches="tight")

        print("Saved category plot to:")
        print(f"  {pdf_path}")
        print(f"  {png_path}")
    else:
        plt.show()

    plt.close()


def generate_optimization_heatmap(
    optimization_results: List[Dict],
    save_path: Optional[str] = None,
    metric: str = "rmse",
    figsize: tuple = (10, 8),
    dpi: int = 300,
) -> None:
    """
    Generate heatmap showing hyperparameter search results.

    Args:
        optimization_results: List of optimization result dictionaries
        save_path: Path to save figure
        metric: Metric to visualize
        figsize: Figure size
        dpi: Resolution

    Example:
        from probmc.paper import generate_optimization_heatmap

        # results could come from a manual rank sweep or hyperparameter search
        optimization_results = [
            {
                "structure_method": "linear",
                "residual_method": "als",
                "rank": 10,
                "rmse_mean": 0.92,
            },
            {
                "structure_method": "linear",
                "residual_method": "als",
                "rank": 15,
                "rmse_mean": 0.89,
            },
        ]

        generate_optimization_heatmap(
            optimization_results,
            save_path='figures/hyperparameter_search.pdf'
        )
    """
    set_publication_style()

    # Convert to DataFrame
    df = pd.DataFrame(optimization_results)

    metric_col = f"{metric}_mean"
    if metric_col not in df.columns:
        raise ValueError(f"Metric {metric} not in optimization results")

    # Pivot for heatmap: structure × residual, color by metric
    # Group by rank in separate subplots
    unique_ranks = sorted(df["rank"].unique())

    n_ranks = len(unique_ranks)
    fig, axes = plt.subplots(1, n_ranks, figsize=figsize, sharey=True)

    if n_ranks == 1:
        axes = [axes]

    for idx, rank in enumerate(unique_ranks):
        df_rank = df[df["rank"] == rank]

        # Pivot table
        pivot = df_rank.pivot_table(
            values=metric_col,
            index="structure_method",
            columns="residual_method",
            aggfunc="first",
        )

        # Heatmap
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".4f",
            cmap="RdYlGn_r",  # Red=bad, Green=good
            cbar=idx == n_ranks - 1,  # Only show colorbar on last plot
            ax=axes[idx],
        )

        axes[idx].set_title(f"Rank={rank}")
        axes[idx].set_xlabel("Residual Method")

        if idx == 0:
            axes[idx].set_ylabel("Structure Method")
        else:
            axes[idx].set_ylabel("")

    fig.suptitle(f"Hyperparameter Search: {metric.upper()}", fontsize=14)
    plt.tight_layout()

    # Save
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        pdf_path = save_path.with_suffix(".pdf")
        png_path = save_path.with_suffix(".png")

        plt.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
        plt.savefig(png_path, dpi=dpi, bbox_inches="tight")

        print("Saved optimization heatmap to:")
        print(f"  {pdf_path}")
        print(f"  {png_path}")
    else:
        plt.show()

    plt.close()
