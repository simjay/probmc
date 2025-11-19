"""
LaTeX table generation from benchmark results.

Generates publication-ready LaTeX tables with proper formatting.
"""

from typing import List, Optional

import numpy as np

from probmc.benchmarks.benchmark import BenchmarkResult


def generate_results_table(
    benchmark_result: BenchmarkResult,
    caption: str = "Benchmark Results",
    label: str = "tab:results",
    metrics: Optional[List[str]] = None,
    include_time: bool = True,
    include_memory: bool = False,
    significance_baseline: Optional[str] = None,
) -> str:
    """
    Generate LaTeX table from benchmark results.

    Args:
        benchmark_result: BenchmarkResult from running a benchmark
        caption: Table caption
        label: LaTeX label for referencing
        metrics: List of metrics to include (default: ['rmse', 'mae'])
        include_time: Include training time column
        include_memory: Include memory usage column
        significance_baseline: Method name to compare against for significance

    Returns:
        LaTeX table string

    Example:
        from probmc.benchmarks.configs import get_canonical_benchmark
        from probmc.paper import generate_results_table

        benchmark_result = get_canonical_benchmark(dataset).run()
        latex = generate_results_table(
            benchmark_result,
            caption="Comparison of canonical baselines",
            label="tab:canonical"
        )

        with open('tables/canonical.tex', 'w') as f:
            f.write(latex)
    """
    if metrics is None:
        metrics = ["rmse", "mae"]

    df = benchmark_result.comparison

    # Start LaTeX table
    latex = r"\begin{table}[t]" + "\n"
    latex += r"\centering" + "\n"
    latex += r"\caption{" + caption + "}\n"
    latex += r"\label{" + label + "}\n"

    # Build column specification
    n_cols = 1 + len(metrics)  # method + metrics
    if include_time:
        n_cols += 1
    if include_memory:
        n_cols += 1

    col_spec = "l" + "c" * (n_cols - 1)
    latex += r"\begin{tabular}{" + col_spec + "}\n"
    latex += r"\toprule" + "\n"

    # Header row
    header = ["Method"]
    for metric in metrics:
        header.append(f"{metric.upper()} $\\downarrow$")
    if include_time:
        header.append("Time (s)")
    if include_memory:
        header.append("Memory (MB)")

    latex += " & ".join(header) + r" \\" + "\n"
    latex += r"\midrule" + "\n"

    # Data rows
    for _, row in df.iterrows():
        method_name = row["method"]

        # Escape underscores for LaTeX
        method_name = method_name.replace("_", r"\_")

        cols = [method_name]

        # Add metrics with mean ± std
        for metric in metrics:
            mean_col = f"{metric}_mean"
            std_col = f"{metric}_std"

            if mean_col in row and std_col in row:
                mean_val = row[mean_col]
                std_val = row[std_col]

                # Bold if best
                if mean_val == df[mean_col].min():
                    cols.append(f"$\\mathbf{{{mean_val:.3f}}}$ $\\pm$ {std_val:.3f}")
                else:
                    cols.append(f"{mean_val:.3f} $\\pm$ {std_val:.3f}")
            else:
                cols.append("--")

        # Add time
        if include_time:
            time_col = "train_time_s_mean"
            if time_col in row:
                cols.append(f"{row[time_col]:.2f}")
            else:
                cols.append("--")

        # Add memory
        if include_memory:
            mem_col = "peak_memory_mb_mean"
            if mem_col in row:
                cols.append(f"{row[mem_col]:.1f}")
            else:
                cols.append("--")

        latex += " & ".join(cols) + r" \\" + "\n"

    # Footer
    latex += r"\bottomrule" + "\n"
    latex += r"\end{tabular}" + "\n"
    latex += r"\end{table}" + "\n"

    return latex


def generate_comparison_table(
    benchmark_result: BenchmarkResult,
    group_by: str = "category",
    caption: str = "Method Comparison by Category",
    label: str = "tab:comparison",
) -> str:
    """
    Generate comparison table grouped by category.

    Args:
        benchmark_result: BenchmarkResult from running a benchmark
        group_by: Column to group by ('category', 'subcategory', etc.)
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX table string
    """
    df = benchmark_result.comparison

    # Check if grouping column exists in metadata
    # For now, create a simpler version

    latex = r"\begin{table}[t]" + "\n"
    latex += r"\centering" + "\n"
    latex += r"\caption{" + caption + "}\n"
    latex += r"\label{" + label + "}\n"
    latex += r"\begin{tabular}{llcc}" + "\n"
    latex += r"\toprule" + "\n"
    latex += "Category & Method & RMSE $\\downarrow$ & Time (s) \\\\\n"
    latex += r"\midrule" + "\n"

    # Group methods (simplified for now)
    for _, row in df.iterrows():
        method = row["method"].replace("_", r"\_")
        rmse = f"{row['rmse_mean']:.3f} $\\pm$ {row['rmse_std']:.3f}"
        time = f"{row['train_time_s_mean']:.2f}"

        # Simple categorization based on method name
        if "soft" in row["method"] or "svd" in row["method"] or "nmf" in row["method"]:
            category = "Rank-based"
        elif "pmf" in row["method"] or "bpmf" in row["method"]:
            category = "Stochastic"
        elif "auto" in row["method"] or "deep" in row["method"]:
            category = "Neural"
        else:
            category = "ProbMC"

        latex += f"{category} & {method} & {rmse} & {time} \\\\\n"

    latex += r"\bottomrule" + "\n"
    latex += r"\end{tabular}" + "\n"
    latex += r"\end{table}" + "\n"

    return latex


def format_scientific_notation(value: float, precision: int = 3) -> str:
    """
    Format value in LaTeX scientific notation if needed.

    Args:
        value: Numeric value
        precision: Decimal precision

    Returns:
        LaTeX formatted string
    """
    if abs(value) < 0.001 or abs(value) > 1000:
        # Use scientific notation
        exp = int(np.floor(np.log10(abs(value))))
        coef = value / (10**exp)
        return f"{coef:.{precision}f} $\\times$ 10^{{{exp}}}$"
    else:
        return f"{value:.{precision}f}"
