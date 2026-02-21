"""Utilities for aggregating benchmark outputs into paper-ready summaries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:  # Optional dependency for statistical tests
    from scipy import stats  # type: ignore

    SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    SCIPY_AVAILABLE = False
    stats = None  # type: ignore


@dataclass
class SuiteSummary:
    suite: str
    comparison_path: Path


def load_comparison_table(summary: SuiteSummary) -> pd.DataFrame:
    df = pd.read_csv(summary.comparison_path)
    df["suite"] = summary.suite
    return df


def aggregate_summaries(summaries: List[SuiteSummary]) -> pd.DataFrame:
    frames = [load_comparison_table(summary) for summary in summaries]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_raw_metrics_from_result(path: Path) -> Tuple[List[Dict], List[str]]:
    """Load raw metrics from result.json (written by benchmark --save-raw)."""
    with open(path, "r") as f:
        payload = json.load(f)
    results = payload.get("results", [])
    columns = list(results[0]["metrics"].keys()) if results else []
    return results, columns


def load_raw_metrics(
    summaries: List[SuiteSummary],
    metrics: Iterable[str],
) -> pd.DataFrame:
    rows = []
    metrics = tuple(metrics)
    for summary in summaries:
        # Use result.json path (comparison_path's directory + result.json)
        result_path = summary.comparison_path.parent / "result.json"
        if not result_path.exists():
            continue
        results, available_metrics = _load_raw_metrics_from_result(result_path)
        if not results:
            continue
        selected_metrics = metrics or available_metrics
        for entry in results:
            meta = entry.get("metadata", {})
            method = meta.get("name", "unknown")
            category = meta.get("category", meta.get("setting_category", "unknown"))
            for metric in selected_metrics:
                value = entry.get("metrics", {}).get(metric)
                if value is None:
                    continue
                rows.append(
                    {
                        "suite": summary.suite,
                        "method": method,
                        "category": category,
                        "metric": metric,
                        "value": float(value),
                    }
                )
    return pd.DataFrame(rows)


def compute_probmc_deltas(
    aggregated: pd.DataFrame, metrics: Iterable[str] = ("rmse",)
) -> pd.DataFrame:
    if aggregated.empty:
        return pd.DataFrame()
    metrics = tuple(metrics)
    rows = []
    for suite, df in aggregated.groupby("suite"):
        probmc_row = df[df["category"] == "probmc"].nsmallest(1, "rmse_mean")
        if probmc_row.empty:
            continue
        probmc = probmc_row.iloc[0]
        baselines = df[df["category"] != "probmc"]
        if baselines.empty:
            continue
        best_baseline = baselines.nsmallest(1, "rmse_mean").iloc[0]
        record = {
            "suite": suite,
            "probmc_method": probmc["method"],
            "baseline_method": best_baseline["method"],
            "probmc_rmse": probmc.get("rmse_mean"),
            "baseline_rmse": best_baseline.get("rmse_mean"),
            "rmse_delta": probmc.get("rmse_mean") - best_baseline.get("rmse_mean"),
        }
        for metric in metrics:
            mean_col = f"{metric}_mean"
            if metric == "rmse":
                continue
            prob_val = probmc.get(mean_col)
            base_val = best_baseline.get(mean_col)
            if prob_val is not None and base_val is not None:
                record[f"probmc_{metric}"] = prob_val
                record[f"baseline_{metric}"] = base_val
                record[f"{metric}_delta"] = prob_val - base_val
        rows.append(record)
    return pd.DataFrame(rows)


def compute_metric_confidence_intervals(
    raw_df: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame()
    if SCIPY_AVAILABLE and stats is not None:  # type: ignore
        z = stats.norm.ppf(1 - alpha / 2)  # type: ignore[attr-defined]
    else:
        z = 1.96
    records = []
    for (suite, method, metric), group in raw_df.groupby(["suite", "method", "metric"]):
        values = group["value"].to_numpy()
        n = values.size
        if n == 0:
            continue
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if n > 1 else 0.0
        margin = z * std / np.sqrt(n) if n > 1 else 0.0
        records.append(
            {
                "suite": suite,
                "method": method,
                "metric": metric,
                "mean": mean,
                "ci_lower": mean - margin,
                "ci_upper": mean + margin,
                "n": n,
            }
        )
    return pd.DataFrame(records)


def compute_confidence_intervals_bootstrap(
    raw_df: pd.DataFrame,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """Bootstrap CIs for per (suite, method, metric) groups. Same schema as compute_metric_confidence_intervals."""
    from probmc.core.metrics import bootstrap_ci

    if raw_df.empty:
        return pd.DataFrame()
    records = []
    for (suite, method, metric), group in raw_df.groupby(["suite", "method", "metric"]):
        values = group["value"].to_numpy()
        n = values.size
        if n == 0:
            continue
        mean = float(np.mean(values))
        ci_lo, ci_hi = bootstrap_ci(
            values, alpha=alpha, n_bootstrap=n_bootstrap, random_state=random_state
        )
        records.append(
            {
                "suite": suite,
                "method": method,
                "metric": metric,
                "mean": mean,
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "n": n,
            }
        )
    return pd.DataFrame(records)


def compute_statistical_tests(
    raw_df: pd.DataFrame, metric: str = "rmse"
) -> pd.DataFrame:
    if raw_df.empty or not SCIPY_AVAILABLE:
        return pd.DataFrame()
    metric_df = raw_df[raw_df["metric"] == metric]
    rows = []
    for suite, suite_df in metric_df.groupby("suite"):
        probmc_values = suite_df[suite_df["category"] == "probmc"]
        if probmc_values.empty:
            continue
        probmc_methods = probmc_values.groupby("method")
        # Usually one ProbMC method per suite
        for probmc_method, probmc_group in probmc_methods:
            probmc_vals = probmc_group["value"].to_numpy()
            for baseline_method, baseline_group in suite_df[
                suite_df["category"] != "probmc"
            ].groupby("method"):
                baseline_vals = baseline_group["value"].to_numpy()
                if baseline_vals.size == 0:
                    continue
                t_stat, p_value = stats.ttest_ind(
                    probmc_vals, baseline_vals, equal_var=False
                )  # type: ignore[attr-defined]
                rows.append(
                    {
                        "suite": suite,
                        "metric": metric,
                        "probmc_method": probmc_method,
                        "baseline_method": baseline_method,
                        "t_stat": float(t_stat),
                        "p_value": float(p_value),
                        "significant": bool(p_value < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def save_outputs(
    aggregated: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    ci_df: Optional[pd.DataFrame] = None,
    stats_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    aggregated_path = output_dir / "aggregated_comparisons.csv"
    aggregated.to_csv(aggregated_path, index=False)
    paths["aggregated_comparisons"] = str(aggregated_path)

    summary_path = output_dir / "probmc_vs_best.csv"
    summary.to_csv(summary_path, index=False)
    paths["probmc_vs_best"] = str(summary_path)

    if ci_df is not None and not ci_df.empty:
        ci_path = output_dir / "confidence_intervals.csv"
        ci_df.to_csv(ci_path, index=False)
        paths["confidence_intervals"] = str(ci_path)

    if stats_df is not None and not stats_df.empty:
        stats_path = output_dir / "statistical_tests.csv"
        stats_df.to_csv(stats_path, index=False)
        paths["statistical_tests"] = str(stats_path)

    return paths
